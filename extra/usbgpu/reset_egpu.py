#!/usr/bin/env python3
"""Recover a TinyGPU-attached NVIDIA eGPU from stale GSP state without a physical power cycle.

After any tinygrad run, GSP stays resident (WPR2 up). The in-driver reset path can't be used over
USB4/Thunderbolt because the FLR re-enumerates the device and invalidates the current server
session's BAR mappings. Running this standalone FLR and then starting a fresh tinygrad process
(which gets fresh mappings) works.

Usage: PYTHONPATH=. python3 extra/usbgpu/reset_egpu.py
"""
import struct, time
from tinygrad.runtime.support.system import System, RemoteCmd

NV_DEVICES = ((0xff00, (0x2200,0x2400,0x2500,0x2600,0x2700,0x2800,0x2b00,0x2c00,0x2d00,0x2f00,0x3f00)),)
WPR2_ADDR_HI = 0x1FA828  # NV_PFB_PRI_MMU_WPR2_ADDR_HI

def rd32(dev, off:int) -> int: return struct.unpack('<I', dev._bulk_read(RemoteCmd.MMIO_READ, 0, off, 4))[0]

if __name__ == "__main__":
  dev = System.pci_probe_device("NV", 0, 0x10de, NV_DEVICES, base_class=0x03)
  dev.bar_info(0)  # establish server-side BAR0 mapping
  boot0, wpr2 = rd32(dev, 0x0), rd32(dev, WPR2_ADDR_HI)
  print(f"device {dev.pcibus}: BOOT0={boot0:#x} WPR2_ADDR_HI={wpr2:#x}")
  if boot0 == 0xffffffff: raise SystemExit("MMIO reads all-ones: power cycle the eGPU (unplug TB, power off 20s, power on, replug)")
  # Always FLR: even after a clean GSP unload (WPR2 down) the next GSP boot drops the TB link unless an FLR happens first.
  print("issuing FLR...")
  dev.reset()
  time.sleep(2)
  boot0, wpr2 = rd32(dev, 0x0), rd32(dev, WPR2_ADDR_HI)
  print(f"after reset: BOOT0={boot0:#x} WPR2_ADDR_HI={wpr2:#x}")
  if boot0 == 0xffffffff or wpr2 != 0: raise SystemExit("reset failed: power cycle the eGPU (unplug TB, power off 20s, power on, replug)")
  print("GPU is clean: run your tinygrad command now (fresh process)")
