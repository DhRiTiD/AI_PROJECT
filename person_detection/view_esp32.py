import serial
import numpy as np
import cv2
import time

# --- CONFIGURATION ---
SERIAL_PORT = "/dev/ttyUSB0"        # Windows: "COM3", "COM4", etc. | Linux/Mac: "/dev/ttyUSB0" or "/dev/ttyACM0"
BAUD_RATE = 921600          # Match your ESP32 console baud rate (e.g., 115200 or 921600)
WIDTH, HEIGHT = 96, 96
FRAME_SIZE = WIDTH * HEIGHT # 9,216 bytes
SYNC_MARKER = b"\xaa\x55\xaa\x55"
DISPLAY_SCALE = 4           # Scales 96x96 up to 384x384 so it's easy to see

def read_exact(ser, num_bytes):
    """Reads an exact number of bytes from serial, waiting until all arrive."""
    buf = bytearray()
    while len(buf) < num_bytes:
        chunk = ser.read(num_bytes - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)

def sync_to_header(ser):
    """Slides a 4-byte window over incoming serial data until SYNC_MARKER is found."""
    window = bytearray()
    while True:
        byte = ser.read(1)
        if not byte:
            return False
        window.extend(byte)
        if len(window) > 4:
            window.pop(0)
        if bytes(window) == SYNC_MARKER:
            return True

def main():
    print(f"Opening {SERIAL_PORT} at {BAUD_RATE} baud...")
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=2.0)

    ser.dtr=False
    ser.rts=False

    # Reset input buffer to clear stale boot logs
    ser.reset_input_buffer()
    print("Connected! Waiting for frames... Press 'q' in the video window to quit.")

    prev_time = time.time()

    try:
        while True:
            # 1. Wait for the 4-byte start marker
            if not sync_to_header(ser):
                print("Timeout waiting for sync marker...")
                continue

            # 2. Read the 9,216 raw grayscale pixels
            raw_frame = read_exact(ser, FRAME_SIZE)
            if raw_frame is None:
                print("Incomplete frame received, resyncing...")
                continue

            # 3. Reshape bytes into a 96x96 2D image array
            img = np.frombuffer(raw_frame, dtype=np.uint8).reshape((HEIGHT, WIDTH))

            # 4. Upscale using nearest-neighbor so individual pixels stay sharp
            img_large = cv2.resize(
                img,
                (WIDTH * DISPLAY_SCALE, HEIGHT * DISPLAY_SCALE),
                interpolation=cv2.INTER_NEAREST
            )

            # Calculate and overlay FPS
            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(
                img_large,
                f"FPS: {fps:.1f}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                255,
                2
            )

            # 5. Show the frame
            cv2.imshow("ESP32 OV3660 Raw Grayscale (96x96)", img_large)

            # Press 'q' to exit cleanly
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        ser.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
