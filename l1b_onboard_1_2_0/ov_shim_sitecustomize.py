import sys, types
try:
    import openvino as _ov
    m = types.ModuleType("openvino.runtime")
    m.Core, m.get_version, m.AsyncInferQueue = _ov.Core, _ov.get_version, _ov.AsyncInferQueue
    sys.modules["openvino.runtime"] = m
except Exception:
    pass
if __import__("os").environ.get("NO_RASTERIO"):
    sys.modules["rasterio"] = None
