# System tuning for llama.cpp Vulkan on a Strix Point laptop

This page covers system-level settings (power, firmware, clocks, thermals) that changed llama.cpp Vulkan
speed on one laptop. None of it is needed to build or run the patched llama.cpp. It only explains why the
same binary can run 20–50 % slower depending on the state of the machine, and what to check first.

**Machine:** Ryzen AI 9 365 (Strix Point), Radeon 880M iGPU (gfx1150, 12 CU), 2×32 GB DDR5-5600 SO-DIMM
(89.6 GB/s on paper), Slimbook EVO15-AI9-STP (QC71-family embedded controller, Uniwill ODM inferred),
Fedora 44, kernel 7.3.3, Mesa RADV, `amd-pstate-epp`, `amd_pmf`. Workload: one ~17.6 GB MoE GGUF,
single user, decode and long-prompt prefill.

**Labels used below:**
- **[measured]** observed on this machine, with A/B runs or telemetry logs.
- **[inferred]** our conclusion from code or data; not confirmed by the vendor.
- **[source]** taken from the linked external source.

Numbers are from different days and different llama.cpp builds. Compare numbers inside one table, not across tables.

## 1. Why system tuning matters here

- **Decode is memory-bandwidth bound.** Each token reads the active weights from DRAM. The large kernels
  already read at 74–84 GB/s. **[measured]** In a long agent session, decode speed followed DRAM read
  bandwidth almost linearly: 38 GB/s → 6.8 tok/s, 47 GB/s → 8.2–8.8 tok/s, 67 GB/s → 11.0 tok/s (same context
  depth range). **[measured]** So anything that lowers DRAM bandwidth (heat, power limits) lowers decode directly.
- **Prefill is power bound.** At a 28 W package limit, the SMU held the GPU clock limit (`current_gfx_maxfreq`)
  at 1863 MHz of 2900 while the socket sat at exactly 28.0 W and the slow-PPT throttle counter kept rising.
  **[measured]** About 14 W of those 28 W went to SoC, fabric and memory, and only ~11 W to the GPU. **[measured]**
- The APU shares one power budget between CPU, GPU and SoC. Desktop activity (a busy web browser) took clock
  away from the GPU and added noise to benchmarks. **[measured]**

## 2. What helped

Apply in this order. All of it is lost on reboot unless noted. Paths assume the iGPU is `card1`; check yours
with `ls /sys/class/drm/`.

| Setting | Effect here | Label |
|---|---|---|
| Power profile `performance` (EPP `performance`) | Required baseline. A mid-run switch to `low-power` dropped decode from ~13 to 8.1 tok/s. | [measured] |
| EC mode change (Fn+F5, then turbo via driver) | Socket power 28 W → ~38 W, ~50 W bursts in turbo; removed the memory slowdown that started at ~78 °C RAM | [measured] |
| Package limits with RyzenAdj (20 → 28 W) | +2 % decode, +3 % prefill vs the 20 W default; superseded by EC turbo | [measured] |
| No GPU clock cap at ~38 W or more | +7 % decode, +13 % prefill vs a 2200 MHz cap | [measured] |
| AC power, lid open, laptop raised | All good runs used these; not isolated by its own A/B | [measured setup] |

### 2.1 Power profile and EPP

Before any run, set the ACPI platform profile to `performance`. With `tuned` (`throughput-performance`) this
also set the CPU EPP to `performance`. **[measured]**

```bash
cat /sys/firmware/acpi/platform_profile_choices          # low-power balanced performance
echo performance | sudo tee /sys/firmware/acpi/platform_profile
cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference   # expect: performance
```

The same can be done over D-Bus (`org.freedesktop.UPower.PowerProfiles`, property `ActiveProfile`).
**Revert:** write the previous value back (`balanced` or `low-power`).

Watch out for anything that changes the profile on its own, for example a service that switches to `low-power`
when the screen locks. On this machine that caused the 13 → 8.1 tok/s drop above. Stop it while measuring and
start it again afterwards. **[measured]**

### 2.2 EC turbo mode (the biggest single change)

The laptop's embedded controller has three modes: energy-saver, balanced and performance ("turbo"). The vendor
manual says these change TDP and fan speed. **[source]** The mode is bit 4 (`FAN_CTRL_TURBO`) of EC register
`0x0751`; bit 7 is "silent". **[source]** This is **not** the same as `platform_profile=performance`: `amd_pmf`
sends power limits to the SMU but does not write this EC bit. **[source + inferred]**

**How it was set:**
1. First with the keyboard: **Fn+F5** (ISO layout; Fn+X on ANSI per the manual **[source]**). Without a driver
   the kernel only logged an unknown key, and the resulting mode was not visible. **[measured]** The key cycles
   performance → energy-saver → balanced **[source]**, so one press can also take you *out* of turbo. This
   happened once and cost 3–5 % in absolute numbers until noticed. **[measured]**
2. Then with the vendor driver `qc71_laptop` (branch `generic_slimbook`), which makes the mode readable and writable:

```bash
# Vendor OBS repository (Fedora 44 build exists)
sudo dnf config-manager addrepo --from-repofile=https://download.opensuse.org/repositories/home:/Slimbook/Fedora_44/home:Slimbook.repo
sudo dnf install akmod-slimbook-qc71 libslimbook1
sudo akmods --force && sudo modprobe qc71_laptop
cat /sys/devices/platform/qc71_laptop/performance_mode   # 1 energy-saver, 2 balanced, 3 performance, -1 both bits
echo 3 | sudo tee /sys/devices/platform/qc71_laptop/performance_mode
```

**Revert:** `echo 2 | sudo tee /sys/devices/platform/qc71_laptop/performance_mode`, then `sudo modprobe -r qc71_laptop`,
`sudo dnf remove akmod-slimbook-qc71 kmod-slimbook-qc71 libslimbook1`, and remove the repository.

Install caveat **[measured]**: the akmod needs `kernel-devel` for the running kernel. When Fedora `updates` no
longer had it, pulling it in also installed a newer `kernel-core` without its modules. Check which kernel
boots by default after installing.

The BIOS also has a setting (Setup → Advanced → Operating Mode → Performance) **[source, not tested here]**.

**What changed [measured]:**
- After the first Fn+F5 press, socket power under load went from 28 W to ~38 W (GPU 12.6 W, CPU 4.9 W in that
  run), above the 28 W that RyzenAdj had set. The driver was not installed yet, so the exact mode reached was not
  visible.
- Later, with the driver: mode 3 (turbo) showed ~50–55 W for 1–2 minutes, then ~40–41 W sustained once a
  ~200 s average reached ~40 W. This looks like normal STAPM/slow-PPT behaviour. **[inferred]** Mode 2
  (balanced) gave ~35–38 W in a 60 s decode load.
- Decode stayed flat at 13.5–13.7 tok/s from 45 °C up to 82 °C RAM. In the default mode the same test lost
  15 % from ~78 °C RAM.
- The RAM heated at the same rate (64 → 78 °C in ~3.7 min in both modes): no clear sign of more fan.
- With turbo, RyzenAdj limits are no longer in charge.

Sources: [qc71_laptop pdev.c](https://raw.githubusercontent.com/Slimbook-Team/qc71_laptop/generic_slimbook/pdev.c),
[ec.h](https://raw.githubusercontent.com/Slimbook-Team/qc71_laptop/slimbook/ec.h),
[events.c](https://raw.githubusercontent.com/Slimbook-Team/qc71_laptop/slimbook/events.c),
[libslimbook](https://raw.githubusercontent.com/Slimbook-Team/libslimbook/main/src/slimbook.h),
[OBS repo](https://download.opensuse.org/repositories/home:/Slimbook/Fedora_44/),
[uniwill-laptop docs](https://docs.kernel.org/7.1/wmi/devices/uniwill-laptop.html),
[amd_pmf sps.c](https://raw.githubusercontent.com/torvalds/linux/master/drivers/platform/x86/amd/pmf/sps.c).

### 2.3 RyzenAdj package limits, and the amd_pmf reset

Before turbo, the GPU power sensor read a flat 20.0 W with the `performance` profile and a 95 W USB-PD charger.
**[measured]** RyzenAdj v0.19 (built from source) raised STAPM, slow and fast limits to 28 W (values in mW):

```bash
sudo ryzenadj --stapm-limit=28000 --slow-limit=28000 --fast-limit=28000
```

Result **[measured]**: about +2 % decode and +3 % prefill. In decode the GPU did not get the extra watts (it
stayed at ~11 W); they went to the CPU cores (1.0 → 3.4 W) and the rest of the SoC (8 → 14 W).
`ryzenadj --info` could not read the PM table here because the kernel has `CONFIG_STRICT_DEVMEM`.

**Revert:** change the platform profile or reboot.

**Caveat: `amd_pmf` can silently undo RyzenAdj.** The driver re-applies the BIOS static-slider limits when
`platform_profile` changes and on *every* `PSY_EVENT_PROP_CHANGED` from *any* power supply, including a wireless
mouse battery or USB-C (UCSI) sources. **[source: kernel code]** That would return the limits to the BIOS values
(~20 W) without notice. **[inferred, not confirmed live]** To detect it without root: if `average_socket_power`
under load stops reaching your limit and sits near 20 W, the limits were reset. Re-run RyzenAdj after profile
or power-source changes.

On Strix Point, RyzenAdj supports `--stapm-limit`, `--fast-limit`, `--slow-limit`, `--slow-time`, `--stapm-time`,
`--tctl-temp`, `--vrm-current`, `--vrmmax-current`, `--vrmsoc-current`, `--vrmsocmax-current` and a few more.
GFX current limits, `--apu-skin-temp`, min/max clock options and `--set-cogfx` return "unsupported family".
**[source]** See [api.c](https://github.com/FlyGoat/RyzenAdj/blob/master/lib/api.c) and
[main.c](https://github.com/FlyGoat/RyzenAdj/blob/master/main.c);
amd_pmf: [core.c](https://github.com/torvalds/linux/blob/master/drivers/platform/x86/amd/pmf/core.c),
[sps.c](https://github.com/torvalds/linux/blob/master/drivers/platform/x86/amd/pmf/sps.c),
[power_supply_core.c](https://github.com/torvalds/linux/blob/master/drivers/power/supply/power_supply_core.c).

### 2.4 GPU clock cap: depends on the power budget

At 28 W (default EC mode), runs sometimes entered a state with *higher* GPU clock (~2480 vs ~2150 MHz), the
same power, 97 % busy, and 35 % lower speed. DRAM reads fell while sclk rose: the GPU waited on memory.
**[measured]** Capping sclk at 2200 MHz removed that drop. **[measured]**

```bash
cd /sys/class/drm/card1/device
echo manual | sudo tee power_dpm_force_performance_level
echo "s 1 2200" | sudo tee pp_od_clk_voltage && echo c | sudo tee pp_od_clk_voltage
# revert
echo r | sudo tee pp_od_clk_voltage && echo c | sudo tee pp_od_clk_voltage
echo auto | sudo tee power_dpm_force_performance_level
```

After the EC mode change (~38 W) the cap only slowed things down: no cap gave +7 % decode and +13 % prefill, with the GPU
reaching 2890 MHz. **[measured]** **Use the cap only if you are stuck at ~28 W or lower.**

### 2.5 Lid, AC, airflow

- All good runs used AC power. Battery was never measured. **[measured setup]**
- Lid open, laptop raised for airflow. One drop in GPU clock was first blamed on a closed lid. That turned out to
  be an analysis error (telemetry from different days was mixed); the closed lid did **not** lower the clock.
  **[measured]** We keep the lid open because the DIMMs run hot (section 4); that benefit is not isolated.

## 3. What did not help, or is not possible

| Tried | Result | Label |
|---|---|---|
| `power_dpm_force_performance_level=high` | Server decode not better than both controls (tg64 +0.9 %, within noise). Uses SoftMin, so the firmware can still throttle. | [measured] + [source] |
| FCLK pinned at 1960 MHz (manual + `pp_dpm_fclk`) | Decode at 24K unchanged (13.11 vs 13.09) for +19 % FCLK and +2 W. A slow-memory episode still happened with FCLK at normal levels. | [measured] |
| Force SOCCLK via `pp_dpm_socclk` | SMU returned `EINVAL` | [measured] |
| Force MCLK / lower memory clock | `pp_dpm_mclk` returns `EINVAL` on this SMU. Lowering it would cost decode in proportion anyway. | [measured] + [source] |
| CPU boost off (`/sys/devices/system/cpu/cpufreq/boost`) | At 28 W: slower (main thread at ~1.5 GHz, long-context runs dropped). Under turbo: saves 3–5 W CPU, cold decode unchanged, RAM heats at the same rate. Rejected. | [measured] |
| `pp_power_profile_mode` / workload hints | Not implemented for SMU 14.0.0; the sysfs file does not exist | [source] + [measured] |
| `power1_cap` (hwmon power limit) | Not exposed on this APU | [source] + [measured] |
| `--gfx-clk` in RyzenAdj | Help says "Renoir only"; on Strix Point it sends an undocumented message. Not used. | [source] |
| `vm.compaction_proactiveness=0` (default 20) | 3 of 5 early slow episodes followed a compaction burst; no clear verdict after setting it to 0 | [measured, inconclusive] |
| Changing the `spd5118` alarm thresholds | Not done. It is unknown what the firmware does with them, and it would only hide the symptom. | [inferred] |

Kernel sources for the SMU 14.0.0 behaviour: [smu_v14_0_0_ppt.c](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/pm/swsmu/smu14/smu_v14_0_0_ppt.c),
[smu_v14_0.c](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/pm/swsmu/smu14/smu_v14_0.c),
[amdgpu_smu.c](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/pm/swsmu/amdgpu_smu.c),
[amdgpu thermal docs](https://docs.kernel.org/gpu/amdgpu/thermal.html),
[amd-pstate docs](https://docs.kernel.org/admin-guide/pm/amd-pstate.html).

## 4. RAM thermals and the memory "slow mode"

### 4.1 Sensors

Each DDR5 SO-DIMM has an SPD hub with a temperature sensor, driven by `spd5118`. **[measured]**

```bash
for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = spd5118 ] && echo "$h $(cat $h/temp1_input)"; done
```

Values are in m°C. Both modules report `temp1_max=55000` and `temp1_crit=85000`, so `temp1_max_alarm` is already
1 during normal inference (seen at 75–76 °C). **[measured]** The driver only exposes the sensor; some systems use it to throttle the memory controller,
but that is firmware, not the kernel. **[source: [spd5118 docs](https://docs.kernel.org/hwmon/spd5118.html)]**

Under sustained inference the DIMMs go from 55 °C to 75 °C in about 1:40, and reach 78–82 °C in normal benchmarks.
A long agent session and a 48K-token prefill both reached 88 °C. **[measured]**

### 4.2 Slow mode

Under sustained decode the memory can enter a "slow mode" **[measured, 2026-12-01]**:
- DRAM reads cap flat at ~38.5 GB/s (vs ~58–61 GB/s normally).
- Clocks do not change: `uclk` 2800 MHz, GPU 2900 MHz. No new SMU throttle counters.
- Decode falls to ~9 tok/s, with the RAM pinned at ~79 °C.
- It entered at ~78.5–79 °C. Once it left at 77.8 °C and then stayed fast up to 80.8 °C, which looks like hysteresis.
- One run reached 87.8 °C without entering it. **Temperature alone does not decide.**

Earlier observations agree that the cause is unclear **[measured]**: in one agent session the DRAM read 38–48 GB/s
at 76–79 °C most of the time, then ~67 GB/s at 80–88 °C. In slow mode the socket drew 37–42 W, in fast mode ~50 W.
In the default EC mode one controlled test slowed down from 78.2 °C; after the EC mode change the same test
stayed fast up to 82 °C. Later runs in the new mode still hit slow mode at ~78.5–81 °C.
A firmware memory-thermal or sustained-power control is the likely explanation. **[inferred]**

### 4.3 A/B: CPU boost on/off (2026-12-01) [measured]

40 responses of 256 tokens each, starting at RAM ≤ 55 °C, EC turbo. Socket and CPU are run averages.

| Run | Boost | Cold decode | 55→75 °C | Socket | CPU | Mean decode |
|---|---|---|---|---|---|---|
| ctl-a | on | 17.20 | 1:45 | 62.0 W | 7.2 W | 17.21 (no slow mode; ended by the 88 °C guard) |
| cand-a | off | 17.33 | 1:44 | 34.2 W | 2.4 W | 11.06 |
| ctl-b | on | 17.33 | 1:37 | 47.4 W | 5.5 W | 11.10 |
| cand-b | off | 17.32 | 1:44 | 35.4 W | 2.4 W | 11.85 |

Boost off saved CPU power but did not slow the DIMM heating or change decode.

### 4.4 Practical advice

- **Cooling first.** Lid open, laptop raised, EC turbo. A cooling pad under the DIMM area is the obvious next
  step (not tested here). **[inferred]**
- **Benchmark from a cold start.** Wait for RAM ≤ 55 °C before each run. Otherwise results are thermal, not
  software: a warm start cost up to ~45 % of decode. **[measured]**
- **Log RAM temperature and DRAM reads together.** A drop in tok/s with flat clocks and DRAM reads stuck near
  38 GB/s is slow mode, not a regression.
- **Use a guard at ~85–88 °C.** We stop the client (not the server mid-batch) when either DIMM reaches 88 °C.
  The sensor's `crit` is 85 °C, so 85 °C is the conservative choice. After stopping, the RAM fell to 60 °C in
  ~3 minutes. **[measured]**

```bash
# Minimal guard: print a warning when any spd5118 sensor reaches 85 °C
while sleep 1; do for h in /sys/class/hwmon/hwmon*; do
  [ "$(cat $h/name)" = spd5118 ] && [ "$(cat $h/temp1_input)" -ge 85000 ] && echo "$(date +%T) RAM hot: $h"
done; done
```

## 5. Monitoring

Read `/sys/class/drm/card1/device/gpu_metrics` (v3.0, 264 bytes on this kernel) every 0.5–1 s, plus the
`spd5118` sensors. The layout is `struct gpu_metrics_v3_0` in
[kgd_pp_interface.h](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/include/kgd_pp_interface.h).
No root needed.

| Field | Unit | Why log it |
|---|---|---|
| `average_socket_power` | mW | Shows which package limit is active (20 / 28 / ~40 / ~50 W) and catches amd_pmf resets |
| `average_gfx_power`, `average_all_core_power` | mW | Where the budget goes (GPU vs CPU) |
| `current_gfx_maxfreq` | MHz | Clock limit the SMU enforces right now; below 2900 under load = power-limited |
| `average_gfxclk_frequency` | MHz | Filtered (~1 s) actual clock |
| `average_fclk_frequency`, `average_uclk_frequency` | MHz | Fabric and memory clock; flat `uclk` 2800 rules out a memory-clock drop |
| `average_dram_reads`, `_writes` | MB/s | The decode signal. **u16: wraps at 65 535.** Under full decode, a value below ~20 000 likely means 65 535 + value. |
| `throttle_residency_{spl,fppt,sppt,thm_core,thm_gfx,thm_soc}` | counters | Cumulative; a delta > 0 between samples means that limiter was active. Normalise with `system_clock_counter` (ns). |
| `temperature_skin` | c°C | Reads 0 here (no sensor), so skin-temperature tracking probably does not limit **[inferred]** |

Notes:
- `stapm_power_limit` and `current_stapm_power_limit` read 65535: the firmware does not fill them. They cannot be
  used to check limits. **[measured]**
- `average_core_power[i]` can exceed `average_all_core_power`; do not sum them without checking. **[measured]**
- Also log the platform profile, the EC mode (`performance_mode`), lid state and AC state with each run, so you can
  reject runs where the environment changed.

## 6. Safety notes

- **RyzenAdj uses an SMU debug interface.** AMD has said it can break the PMF and EC state machines
  ([LKML](https://lkml.iu.edu/hypermail/linux/kernel/2412.2/05704.html)). Use it only if you accept that.
- **VRM limits.** Do not raise TDC/EDC current limits (`--vrm*-current`) beyond what the laptop's voltage regulators
  can deliver. We did not touch them.
- **EC writes.** Use only the vendor driver's `performance_mode`. Do not write raw EC registers, do not touch
  `manual_control`, and do not load `uniwill-laptop force=1` or tuxedo-drivers alongside it. The kernel docs warn
  that "randomly poking the EC can potentially cause damage to the machine". **[source]**
- **Fan boost via `pwm1_enable=0`** exists only if the EC advertises it, and returning to auto sets the *silent*
  bit by mistake. Not used here. **[source]**
- **Temperatures.** Higher package limits mean more sustained heat; the DIMMs already reach 85–88 °C under long loads.
- **Restore** profile, clocks and services after measuring. Most settings here are lost on reboot; the EC mode and
  any installed driver are not.
- **None of this is required** to run the patched llama.cpp. On a stock system it runs correctly, only slower.

## Related external reports

- Chips and Cheese on the Strix Point iGPU and its memory bandwidth:
  [article](https://old.chipsandcheese.com/2024/08/24/amds-radeon-890m-strix-points-bigger-igpu/). **[source]**
- Framework 13 (HX 370) with llama.cpp Vulkan: power-saver → performance gave +120 % pp512 and +36 % tg128; same
  MCLK table (1000/2400/2800): [blog post](https://msf.github.io/blogpost/local-llm-performance-framework13.html). **[source]**
- DPM `high` on a discrete GPU (different architecture): +14 % decode, up to −17 % prefill:
  [llama.cpp discussion #21043](https://github.com/ggml-org/llama.cpp/discussions/21043). **[source]**
