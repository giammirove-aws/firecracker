# Copyright 2024 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test that validates that seccompiler filters work as expected"""

import json
import platform
import resource
from pathlib import Path

import pytest
import seccomp

from framework import utils

ARCH = platform.machine()

FC_FILTER_PATH = Path(f"../resources/seccomp/{ARCH}-unknown-linux-musl.json")
FILTER_THREADS = list(json.loads(FC_FILTER_PATH.read_text(encoding="ascii")))


@pytest.fixture
def bin_test_syscall(tmp_path):
    """Build the test_syscall binary."""
    test_syscall_bin = tmp_path / "test_syscall"
    compile_cmd = f"musl-gcc -static host_tools/test_syscalls.c -o {test_syscall_bin}"
    utils.check_output(compile_cmd)
    assert test_syscall_bin.exists()
    yield test_syscall_bin.resolve()


@pytest.mark.parametrize("thread", FILTER_THREADS)
def test_validate_filter(seccompiler, bin_test_syscall, monkeypatch, tmp_path, thread):
    """Assert that the seccomp filter for one thread matches the JSON description."""

    fc_filter = json.loads(FC_FILTER_PATH.read_text(encoding="ascii"))

    # cd to a tmp dir because we may generate a bunch of intermediate files
    monkeypatch.chdir(tmp_path)
    # prevent coredumps, including piped ones (see `--ulimit core=1` in tools/devtool)
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1))

    seccompiler.compile(fc_filter, split_output=True)

    # With split_output=True, individual .bpf files are created for each thread
    arch = seccomp.Arch.X86_64 if ARCH == "x86_64" else seccomp.Arch.AARCH64
    filter_data = fc_filter[thread]
    filter_path = Path(f"{thread}.bpf")
    assert filter_path.exists(), f"Expected {filter_path} to be created by seccompiler"

    # for each rule, run the helper program and execute a syscall
    for rule in filter_data["filter"]:
        print(filter_path, rule)
        syscall = rule["syscall"]
        # this one cannot be called directly
        if syscall in ["rt_sigreturn"]:
            continue
        syscall_id = seccomp.resolve_syscall(arch, syscall)
        cmd = f"{bin_test_syscall} {filter_path} {syscall_id}"
        if "args" not in rule:
            # syscall should be allowed with any arguments and exit 0
            assert utils.run_cmd(cmd).returncode == 0
        else:
            allowed_args = [0] * 4
            # if we call it with allowed args, it should exit 0
            for arg in rule["args"]:
                allowed_args[arg["index"]] = arg["val"]
            allowed_str = " ".join(str(x) for x in allowed_args)
            assert utils.run_cmd(f"{cmd} {allowed_str}").returncode == 0
            # for each allowed arg try a different number
            for arg in rule["args"]:
                bad_args = allowed_args.copy()
                if isinstance(arg["op"], dict) and "masked_eq" in arg["op"]:
                    # For masked_eq, flip the mask bit to violate the check
                    bad_args[arg["index"]] = str(arg["val"] ^ arg["op"]["masked_eq"])
                else:
                    # We just add 1000000 to the allowed arg and assume it
                    # is not something we allow in another rule. While not
                    # perfect it works in practice.
                    bad_args[arg["index"]] = str(arg["val"] + 1_000_000)
                unallowed_str = " ".join(str(x) for x in bad_args)
                outcome = utils.run_cmd(f"{cmd} {unallowed_str}")
                # if we call it with unallowed args, it should exit 159
                # 159 = 128 (abnormal termination) + 31 (SIGSYS)
                assert outcome.returncode == 159


# Protection and flag values, so the table below reads like the syscalls.
PROT_NONE, PROT_READ, PROT_WRITE, PROT_EXEC = 0, 1, 2, 4
MAP_SHARED, MAP_PRIVATE, MAP_ANONYMOUS = 0x01, 0x02, 0x20

# (name, syscall, args, {thread: allowed}) for the default filters. musl's
# allocator falls back to `mmap(PROT_NONE)` + `mprotect(PROT_READ|PROT_WRITE)`
# for its metadata once `brk` fails, from any thread that allocates, so every
# thread must allow that pair. Anything that can make memory executable must
# trap on every thread.
FILTER_CASES = [
    (
        "musl metadata reserve",
        "mmap",
        [0, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS],
        {"vmm": True, "api": True, "vcpu": True, "blk_worker": True},
    ),
    (
        "musl metadata enable",
        "mprotect",
        [0, 4096, PROT_READ | PROT_WRITE],
        {"vmm": True, "api": True, "vcpu": True, "blk_worker": True},
    ),
    (
        "shared PROT_NONE mapping",
        "mmap",
        [0, 4096, PROT_NONE, MAP_SHARED | MAP_ANONYMOUS],
        {"vmm": False, "api": False, "vcpu": False, "blk_worker": False},
    ),
    (
        "executable anonymous mapping",
        "mmap",
        [0, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS],
        {"vmm": False, "api": False, "vcpu": False, "blk_worker": False},
    ),
    (
        "make memory executable",
        "mprotect",
        [0, 4096, PROT_READ | PROT_EXEC],
        {"vmm": False, "api": False, "vcpu": False, "blk_worker": False},
    ),
    (
        "make memory read/write/executable",
        "mprotect",
        [0, 4096, PROT_READ | PROT_WRITE | PROT_EXEC],
        {"vmm": False, "api": False, "vcpu": False, "blk_worker": False},
    ),
    (
        "make memory read-only",
        "mprotect",
        [0, 4096, PROT_READ],
        {"vmm": True, "api": False, "vcpu": False, "blk_worker": False},
    ),
]


@pytest.mark.parametrize(
    "name,syscall,args,expected", FILTER_CASES, ids=[c[0] for c in FILTER_CASES]
)
def test_filter_cases(
    seccompiler, bin_test_syscall, monkeypatch, tmp_path, name, syscall, args, expected
):
    """Assert the default filters allow or trap specific syscalls, per thread."""
    assert set(expected) == set(FILTER_THREADS), f"{name}: table must list every thread"

    fc_filter = json.loads(FC_FILTER_PATH.read_text(encoding="ascii"))
    monkeypatch.chdir(tmp_path)
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1))
    seccompiler.compile(fc_filter, split_output=True)

    arch = seccomp.Arch.X86_64 if ARCH == "x86_64" else seccomp.Arch.AARCH64
    syscall_id = seccomp.resolve_syscall(arch, syscall)
    args_str = " ".join(str(x) for x in args)
    wrong = []
    for thread, allowed in expected.items():
        outcome = utils.run_cmd(
            f"{bin_test_syscall} {thread}.bpf {syscall_id} {args_str}"
        )
        # 0: the syscall ran; 159 = 128 + SIGSYS: the filter trapped it
        if outcome.returncode != (0 if allowed else 159):
            wrong.append(f"{thread} {'trapped' if allowed else 'allowed'} it")
    assert not wrong, f"{name} ({syscall} {args_str}): " + ", ".join(wrong)
