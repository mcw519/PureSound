"""Compatibility entry point for the DPCRN live benchmark."""

if __package__:
    from .benchmark_dpcrn_realtime import main
else:
    from benchmark_dpcrn_realtime import main

if __name__ == "__main__":
    main()
