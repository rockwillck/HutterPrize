class _T:
    def __class_getitem__(cls, item):
        return object


Float = Float16 = Float32 = BFloat16 = Int = Int8 = Int16 = Int32 = Int64 = UInt8 = Bool = Shaped = _T


def __getattr__(name):
    return _T
