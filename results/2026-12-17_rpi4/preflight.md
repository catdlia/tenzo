# Raspberry Pi 4B Preflight (`P0.1`, `2026-12-17`)

**Gate verdict: `PASS` (`RUN_TIMED=1`)** — 64-bit `arm64`, power clean (`throttled=0x0` in 45/45 4-core and 5/5 1-core samples), thermal clean (idle `37.4–38.4 °C`, peak `60.8 °C < 80.0 °C`), `13 GiB` free on `/dev/sda2` (`>= 6 GB`), GitHub runners disabled/inactive, detached `setsid nohup` survival verified.

## 1. Hardware, Architecture, and OS
- **Board:** `Raspberry Pi 4 Model B Rev 1.5` (`rpi4`)
- **CPU:** `ARM Cortex-A72`, 4 cores (`0-3`), 1 thread/core, `128 KiB` L1d (4×32 KiB), `192 KiB` L1i (4×48 KiB), `1 MiB` shared L2
- **ISA flags:** `fp asimd evtstrm crc32 cpuid` (**ARMv8.0-A + NEON, NO `asimddp` / dotprod**)
- **OS & Kernel:** `Debian GNU/Linux 13 (trixie)`, `Linux rpi4 6.18.60+rpt-rpi-v8 #1 SMP PREEMPT Debian 1:6.18.60-1+rpt1 (2026-11-03) aarch64 GNU/Linux`
- **Userland:** `dpkg --print-architecture` = `arm64`, `getconf LONG_BIT` = `64`
- **RAM:** `7818 MiB` total (`2948 MiB` free, `4642 MiB` buff/cache, `7485 MiB` available)
- **Swap:** `/dev/zram0` `2047 MiB` (`zstd`, `140 KiB` used); `vmstat 1 5` showed `si=0 so=0`, `99–100%` idle
- **Disk (`/`):** `/dev/sda2` `28G` total, `15G` used, **`13G` free** (`54%` used; USB `DataTraveler 3.0`)

## 2. Firmware, Clocks, and Governor
- **Firmware (`vcgencmd version`):** `Sep 14 2026 14:49:30` (`a86983925695a7e63166327d7c002d64040ed31d`, clean release)
- **Boot config:** `arm_freq=2147`, `over_voltage=6`, `force_turbo=0`
- **Governor (`cpu0..3`):** `ondemand` (`scaling_min_freq=600000`, `scaling_max_freq=2200000`) — unchanged (`SUDO_NEEDS_PASS`)
- **Measured ARM clock:** `2100.5 MHz` idle probe -> **`2147.50–2147.55 MHz`** steady across all load samples

## 3. Power & Thermal Load Test (`90 s` 4-core + `10 s` 1-core)
- **Idle baseline:** `throttled=0x0`, `temp=37.4–38.4 °C`
- **4-core load (`4 × sha256sum /dev/zero`, `90 s`, 45 samples every `2 s`):**
  - `throttled`: `0x0` in **45 / 45** samples (`0` current bits, `0` new sticky bits; post-load `0x0`)
  - Temperature: `48.2 °C` (`s=01`) -> **`60.8 °C` max** (`s=41`, `< 80.0 °C`; final `60.3 °C`)
  - ARM clock: `2147.50–2147.55 MHz` in **45 / 45** samples
- **1-core load (`1 × sha256sum /dev/zero`, `10 s`, 5 samples every `2 s`):**
  - `throttled`: `0x0` in **5 / 5** samples
  - Temperature: `48.7–50.6 °C`
  - ARM clock: `2147.50–2147.55 MHz` in **5 / 5** samples (confirms `ondemand` locks to max clock on 1-thread workloads too)

## 4. Services, Processes, Access, and Detach Verification
- **Time:** `NTP service: active`, `System clock synchronized: yes` (`Europe/Kyiv EET`)
- **Access:** Docker without sudo = **`yes`** (`0` containers, `0` images initially); passwordless sudo = **`no`**; `Linger=no`
- **GitHub runners:** `actions.runner.*` all **`disabled`** and inactive; zero `Runner.Listener` processes
- **Other active system units / 60s CPU top (`window=60.01s`):**
  - `hryah-screen.service` (`python3` `fb-status.py`): `1.57%` of 1 core (`~0.39%` of 4 cores) — system service, cannot stop without sudo, recorded as baseline
  - `tailscaled.service`: `0.32%`
  - `omnihub.service` (`server.py 8086`): `< 0.05%` — system service, recorded only
  - Timers: `hryah-status.timer` (every 3m), `apt-daily.timer` (`19:18 EET`), `apt-daily-upgrade.timer` (`06:29 EET`)
  - Crontab: empty
- **Detached process test:** `setsid nohup` sleep `120 s` survived SSH disconnect (`PPID=1`) and wrote `~/tenzo-bench/.detach_test.ok` cleanly at `+120 s`.

### Owner Service Cleanup Addendum (2026-12-17 20:03 EET)
- Owner permanently disabled unneeded units: `hryah-status.timer`, `hryah-screen.service`, `omnihub.service`.
- Owner stopped until reboot: `apt-daily.timer`, `apt-daily-upgrade.timer`.
- Post-cleanup state recorded before timed runs: all 5 listed units/timers `inactive`, 17 active running services remaining (with `tailscaled` and SSH/Docker baseline), `7.6 GiB` free on `/`.
- **End-of-queue rule:** Do NOT re-enable or start any of these 5 units/timers at the end of the benchmark queue.
