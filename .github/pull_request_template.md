## Summary

<!-- What changes and why. -->

## Verification

- [ ] Builds in both the native (`GGML_NATIVE=ON`) and portable (`GGML_BACKEND_DL=ON` + `GGML_CPU_ALL_VARIANTS=ON`) configurations
- [ ] Any change that touches the math is behind its own `AIDEV_*` flag (default off) and was verified for identical output against the unflagged path, or is documented as output-affecting
