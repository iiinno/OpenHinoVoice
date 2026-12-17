# Preserve JNI bridge class and all native methods for Rust FFI (libohv_mobile_ffi.so)
-keep class dev.openhinovoice.ffi.NativeVoiceBridge {
    native <methods>;
    <init>(...);
}
-keepclassmembers class dev.openhinovoice.ffi.NativeVoiceBridge {
    *;
}
