"""WiSense: sensing people through walls with WiFi CSI (ESP32 boxes + a small neural network).

    config.py      all constants and default settings
    recording.py   read a recorded session folder
    features.py    CSI -> model input (the same code in training and live), empty-room baseline
    dataset.py     labels, train/validation split, batches with augmentation
    model.py       WiSenseNet
    train.py       training, ONNX export, metrics, leave-one-recording-out test
    baselines.py   the simple methods it is compared with (incl. a random forest)
    live.py        live prediction with ONNX Runtime
    camera.py      camera location labels (only while recording)
    hub/           the server: receives the boxes' data, records, voice coach, dashboard, live model
"""
__version__ = "1.0.0"
