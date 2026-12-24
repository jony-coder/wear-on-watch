"""Turn a quantised model into C, compile it for a Cortex-M4, and run that machine code in an emulator."""
from pathlib import Path
import subprocess
import sys
import numpy as np
from .model import KERNEL, STRIDES

CDIR = Path(__file__).resolve().parent.parent / "c"
# Bangle.js 1, the watch WEAR was recorded with (espruino.com/Bangle.js+Technical)
WATCH = dict(name="Bangle.js 1 (nRF52832, Cortex-M4F)", mhz=64, flash=512 * 1024, ram=64 * 1024)


def _array(ctype, name, a):
    a = np.asarray(a).ravel()
    body = ",".join(float(v).hex() + "f" for v in a) if ctype == "float" else ",".join(map(str, a.tolist()))
    return f"static const {ctype} {name}[] = {{{body}}};\n"


def write_header(q, samples, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ch = [q["layers"][0]["w"].shape[1]] + [L["w"].shape[0] for L in q["layers"]]
    t, sizes = samples, [samples * ch[0]]
    for c, s in zip(ch[1:], STRIDES):
        t = -(-t // s)
        sizes.append(t * c)
    s = "/* generated - do not edit */\n#include \"engine.h\"\n"
    for k, v in dict(SAMPLES=samples, CHANNELS=ch[0], KERNEL=KERNEL, N_LAYERS=len(ch) - 1, LAST_CH=ch[-1],
                     CLASSES=len(q["fc_b"]), BUF_A=max(sizes[0::2]), BUF_B=max(sizes[1::2])).items():
        s += f"#define {k} {v}\n"
    s += _array("float", "in_scale", q["in_scale"]) + _array("float", "in_offset", q["in_offset"])
    for i, L in enumerate(q["layers"]):
        s += _array("int8_t", f"w{i}", L["w"].transpose(0, 2, 1))        # (out, in, k) -> (out, k, in)
        s += _array("int32_t", f"b{i}", L["b"]) + _array("float", f"m{i}", L["m"])
    s += _array("int8_t", "fc_w", q["fc_w"]) + _array("int32_t", "fc_b", q["fc_b"])
    s += "static const conv_t layers[] = {" + ",".join(
        f"{{w{i},b{i},m{i},{L['w'].shape[1]},{L['w'].shape[0]},{L['stride']}}}"
        for i, L in enumerate(q["layers"])) + "};\n"
    (out_dir / "model.h").write_text(s)
    return out_dir


def _zig(*args):
    subprocess.run([sys.executable, "-m", "ziglang", "cc", *map(str, args)], check=True)


def run_on_host(build, raw):
    """Compile for this computer and return the logits of every window."""
    exe = Path(build) / "host"
    _zig("-O2", "-ffp-contract=off", "-I", build, "-I", CDIR, CDIR / "engine.c", CDIR / "host.c", "-o", exe)
    out = subprocess.run([exe], input=raw.astype("<f4").tobytes(), capture_output=True, check=True).stdout
    return np.frombuffer(out, "<i4").reshape(len(raw), -1)


def compile_m4(build):
    """Link the engine at the nRF52's flash/RAM addresses."""
    build = Path(build)
    (build / "watch.ld").write_text(
        "ENTRY(har_predict)\nSECTIONS {\n"
        " .text 0x00000000 : { *(.text*) *(.rodata*) }\n"
        " .ARM.exidx : { *(.ARM.exidx*) }\n"
        " . = 0x20000000;\n .data : { *(.data*) }\n .bss : { *(.bss*) *(COMMON) }\n}\n")
    elf = build / "watch.elf"
    _zig("-target", "thumb-freestanding-eabihf", "-mcpu=cortex_m4+vfp4d16sp", "-O2", "-g0", "-ffp-contract=off",
         "-fno-sanitize=all", "-fno-unwind-tables", "-nostdlib", "-static", "-Wl,-e,har_predict", "-Wl,-T," + str(build / "watch.ld"),
         "-I", build, "-I", CDIR, CDIR / "engine.c", CDIR / "mem.c", "-o", elf)
    return elf


def run_on_m4(elf, raw, classes=19):
    """Execute the Cortex-M4 binary in Unicorn.

    Returns logits, instructions for one window, flash and RAM bytes (RAM includes the measured stack).
    The emulator counts instructions, not clock cycles: real cycles are higher."""
    from elftools.elf.elffile import ELFFile
    from unicorn import Uc, UC_ARCH_ARM, UC_MODE_THUMB, UC_MODE_MCLASS, UC_HOOK_CODE
    from unicorn import arm_const as A
    INPUT, OUTPUT, STACK, END = 0x30000000, 0x30010000, 0x20020000, 0x00200000
    uc = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS)
    uc.ctl_set_cpu_model(A.UC_CPU_ARM_CORTEX_M4)
    uc.mem_map(0, 1 << 20)
    uc.mem_map(0x20000000, 1 << 17)
    uc.mem_map(INPUT, 1 << 17)
    uc.mem_map(END, 1 << 12)
    flash = ram = 0
    with open(elf, "rb") as f:
        e = ELFFile(f)
        entry = e.header.e_entry
        for s in e.iter_sections():
            if not s["sh_flags"] & 2 or not s["sh_size"]:            # not loaded on the device
                continue
            if s["sh_type"] != "SHT_NOBITS":
                uc.mem_write(s["sh_addr"], s.data())
                flash += s["sh_size"]
            if s["sh_addr"] >= 0x20000000:
                ram += s["sh_size"]
    count, lowest = [0], [STACK]

    def step(u, addr, size, _):
        count[0] += 1
        sp = u.reg_read(A.UC_ARM_REG_SP)
        if sp < lowest[0]:
            lowest[0] = sp

    hook = uc.hook_add(UC_HOOK_CODE, step)
    logits = []
    for i, w in enumerate(raw):
        if i == 1:
            uc.hook_del(hook)           # counting is slow; one window is enough, the work is the same
        uc.mem_write(INPUT, w.astype("<f4").tobytes())
        uc.reg_write(A.UC_ARM_REG_R0, INPUT)
        uc.reg_write(A.UC_ARM_REG_R1, OUTPUT)
        uc.reg_write(A.UC_ARM_REG_SP, STACK)
        uc.reg_write(A.UC_ARM_REG_LR, END | 1)
        uc.emu_start(entry | 1, END)
        logits.append(np.frombuffer(uc.mem_read(OUTPUT, 4 * classes), "<i4"))
    return np.array(logits), count[0], flash, ram + STACK - lowest[0]
