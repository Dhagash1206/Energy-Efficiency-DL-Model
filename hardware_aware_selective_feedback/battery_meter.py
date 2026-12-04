"""Whole-laptop energy from the battery while unplugged (Windows).

On battery, every joule the laptop uses (GPU, CPU, memory, display, fans, VRM
losses) comes out of the pack, so pack energy is a whole-system boundary that
needs no external power meter. Two estimates are reported for a block:

* integrated discharge rate: the battery driver's instantaneous rate (mW),
  sampled every `interval` seconds in a background thread and integrated;
* capacity delta: remaining capacity (mWh) before minus after.

Capacity updates in coarse steps (often tens of mWh), so use blocks of minutes,
not single requests. Reads use the battery IOCTL interface directly through
ctypes (no PowerShell per sample, so the sampler adds negligible CPU load).
"""

import ctypes
import ctypes.wintypes as wt
import platform
import threading
import time
from typing import Any, Dict, List, Optional

GUID_DEVCLASS_BATTERY = "{72631E54-78A4-11D0-BCF7-00AA00B7B32A}"
IOCTL_BATTERY_QUERY_TAG = 0x294040
IOCTL_BATTERY_QUERY_STATUS = 0x29404C
BATTERY_POWER_ON_LINE = 0x00000001
BATTERY_DISCHARGING = 0x00000002


class GUID(ctypes.Structure):
    _fields_ = [("Data1", wt.DWORD), ("Data2", wt.WORD), ("Data3", wt.WORD), ("Data4", ctypes.c_ubyte * 8)]


class SP_DEVICE_INTERFACE_DATA(ctypes.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("InterfaceClassGuid", GUID), ("Flags", wt.DWORD),
                ("Reserved", ctypes.c_size_t)]


class BATTERY_WAIT_STATUS(ctypes.Structure):
    _fields_ = [("BatteryTag", wt.ULONG), ("Timeout", wt.ULONG), ("PowerState", wt.ULONG),
                ("LowCapacity", wt.ULONG), ("HighCapacity", wt.ULONG)]


class BATTERY_STATUS(ctypes.Structure):
    _fields_ = [("PowerState", wt.ULONG), ("Capacity", wt.ULONG), ("Voltage", wt.ULONG),
                ("Rate", wt.LONG)]


def _guid(text: str) -> GUID:
    ole32 = ctypes.OleDLL("ole32")
    guid = GUID()
    ole32.CLSIDFromString(ctypes.c_wchar_p(text), ctypes.byref(guid))
    return guid


class Battery:
    """One battery device opened through SetupAPI + IOCTL_BATTERY_QUERY_STATUS."""

    def __init__(self, index: int = 0):
        if platform.system() != "Windows":
            raise OSError("Battery measurement is implemented for Windows only")
        setupapi = ctypes.WinDLL("setupapi", use_last_error=True)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        setupapi.SetupDiGetClassDevsW.restype = ctypes.c_void_p
        setupapi.SetupDiGetClassDevsW.argtypes = [ctypes.POINTER(GUID), wt.LPCWSTR, wt.HWND, wt.DWORD]
        setupapi.SetupDiEnumDeviceInterfaces.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(GUID), wt.DWORD,
            ctypes.POINTER(SP_DEVICE_INTERFACE_DATA)]
        setupapi.SetupDiGetDeviceInterfaceDetailW.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(SP_DEVICE_INTERFACE_DATA), ctypes.c_void_p, wt.DWORD,
            ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
        setupapi.SetupDiDestroyDeviceInfoList.argtypes = [ctypes.c_void_p]
        kernel.CreateFileW.restype = wt.HANDLE
        kernel.CreateFileW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ctypes.c_void_p, wt.DWORD,
                                       wt.DWORD, wt.HANDLE]
        kernel.DeviceIoControl.argtypes = [wt.HANDLE, wt.DWORD, ctypes.c_void_p, wt.DWORD,
                                           ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD),
                                           ctypes.c_void_p]
        kernel.CloseHandle.argtypes = [wt.HANDLE]
        self._kernel = kernel

        guid = _guid(GUID_DEVCLASS_BATTERY)
        devices = setupapi.SetupDiGetClassDevsW(ctypes.byref(guid), None, None, 0x2 | 0x10)
        if not devices or devices == ctypes.c_void_p(-1).value:
            raise OSError("No battery device class")
        try:
            data = SP_DEVICE_INTERFACE_DATA()
            data.cbSize = ctypes.sizeof(SP_DEVICE_INTERFACE_DATA)
            if not setupapi.SetupDiEnumDeviceInterfaces(devices, None, ctypes.byref(guid), index,
                                                        ctypes.byref(data)):
                raise OSError("No battery found (desktop or battery removed?)")
            required = wt.DWORD()
            setupapi.SetupDiGetDeviceInterfaceDetailW(devices, ctypes.byref(data), None, 0,
                                                      ctypes.byref(required), None)
            buffer = ctypes.create_string_buffer(required.value)
            # cbSize of SP_DEVICE_INTERFACE_DETAIL_DATA_W: 8 on 64-bit, 6 on 32-bit
            ctypes.c_uint32.from_buffer(buffer).value = 8 if ctypes.sizeof(ctypes.c_void_p) == 8 else 6
            if not setupapi.SetupDiGetDeviceInterfaceDetailW(devices, ctypes.byref(data), buffer,
                                                             required, None, None):
                raise OSError(f"SetupDiGetDeviceInterfaceDetailW failed: {ctypes.get_last_error()}")
            path = ctypes.wstring_at(ctypes.addressof(buffer) + 4)
        finally:
            setupapi.SetupDiDestroyDeviceInfoList(devices)

        handle = kernel.CreateFileW(path, 0xC0000000, 0x3, None, 3, 0x80, None)
        if handle in (None, wt.HANDLE(-1).value):
            raise OSError(f"Cannot open battery: {ctypes.get_last_error()}")
        self._handle = handle
        wait, tag, returned = wt.ULONG(0), wt.ULONG(0), wt.DWORD()
        if not kernel.DeviceIoControl(handle, IOCTL_BATTERY_QUERY_TAG, ctypes.byref(wait),
                                      ctypes.sizeof(wait), ctypes.byref(tag), ctypes.sizeof(tag),
                                      ctypes.byref(returned), None) or not tag.value:
            self.close()
            raise OSError("Battery tag query failed")
        self._tag = tag.value

    def status(self) -> Dict[str, Any]:
        request = BATTERY_WAIT_STATUS(BatteryTag=self._tag)
        status, returned = BATTERY_STATUS(), wt.DWORD()
        if not self._kernel.DeviceIoControl(self._handle, IOCTL_BATTERY_QUERY_STATUS,
                                            ctypes.byref(request), ctypes.sizeof(request),
                                            ctypes.byref(status), ctypes.sizeof(status),
                                            ctypes.byref(returned), None):
            raise OSError(f"Battery status query failed: {ctypes.get_last_error()}")
        unknown = 0xFFFFFFFF
        rate = status.Rate if status.Rate != -0x80000000 else None
        return {
            "capacity_mwh": None if status.Capacity == unknown else status.Capacity,
            "rate_mw": rate,  # negative while discharging
            "voltage_mv": None if status.Voltage == unknown else status.Voltage,
            "power_online": bool(status.PowerState & BATTERY_POWER_ON_LINE),
            "discharging": bool(status.PowerState & BATTERY_DISCHARGING),
        }

    def close(self):
        if getattr(self, "_handle", None):
            self._kernel.CloseHandle(self._handle)
            self._handle = None


class BatteryBlock:
    """Context manager measuring pack energy over a block of work.

    with BatteryBlock() as block:
        ...work...
    block.result -> {"integrated_j", "capacity_delta_j", "seconds", "mean_power_w", ...}
    """

    def __init__(self, interval: float = 0.5, battery: Optional[Battery] = None, require_unplugged=True):
        self.interval = interval
        self.battery = battery or Battery()
        self.require_unplugged = require_unplugged
        self.samples: List[Dict[str, Any]] = []
        self.result: Dict[str, Any] = {}
        self._stop = threading.Event()

    def _sample(self):
        last = time.perf_counter()
        while not self._stop.wait(self.interval):
            now = time.perf_counter()
            status = self.battery.status()
            status["dt"] = now - last
            last = now
            self.samples.append(status)

    def __enter__(self):
        start = self.battery.status()
        if self.require_unplugged and start["power_online"]:
            raise RuntimeError("Laptop is on AC power: unplug it for whole-system battery measurement")
        self.start_status = start
        self.start_time = time.perf_counter()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        end = self.battery.status()
        seconds = time.perf_counter() - self.start_time
        integrated = sum(-(s["rate_mw"] or 0) / 1000 * s["dt"] for s in self.samples)
        delta = None
        if self.start_status["capacity_mwh"] is not None and end["capacity_mwh"] is not None:
            delta = (self.start_status["capacity_mwh"] - end["capacity_mwh"]) * 3.6
        self.result = {
            "seconds": seconds,
            "integrated_j": integrated,
            "capacity_delta_j": delta,
            "mean_power_w": integrated / seconds if seconds else None,
            "samples": len(self.samples),
            "plugged_in_during_block": any(s["power_online"] for s in self.samples),
            "start_capacity_mwh": self.start_status["capacity_mwh"],
            "end_capacity_mwh": end["capacity_mwh"],
        }
        return False


def main():
    battery = Battery()
    print(battery.status())
    battery.close()


if __name__ == "__main__":
    main()
