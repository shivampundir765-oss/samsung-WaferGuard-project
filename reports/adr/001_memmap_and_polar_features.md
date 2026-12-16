# ADR-001: Memory-Mapped uint8 Wafer Storage & Polar Feature Extraction

- **Status:** Accepted
- **Context:** Full WM-811K contains ~811k maps (~172k labelled) of varying dimensions. Loading float32 tensors eagerly into RAM violates the `< 1 GB` RSS SLA and causes process-pickling bottlenecks in `ProcessPoolExecutor`.
- **Decision:** Store resized `64x64x3` wafer maps in a single `np.uint8` memmap (`wafer_maps.npy`, ~12 KB/wafer) and open read-only views inside `MemmapWaferDataset.__getitem__` and worker processes (`extract_memmap_parallel` passes only `(memmap_path, start, end)` spans).
- **Consequences:** Peak RSS stays flat well below 1 GB during streaming inference and polar feature extraction.
