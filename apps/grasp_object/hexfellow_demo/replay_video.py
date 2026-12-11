"""Export the recorded Maver pickup as an annotated MuJoCo replay."""

from bisect import bisect_right
from math import ceil, isfinite
from pathlib import Path
from subprocess import PIPE, Popen
from tempfile import TemporaryDirectory


def write_replay_video(model, frames, path, *, side="right", fps=30) -> Path:
    """Render full native qpos samples at their recorded times, without opening a viewer."""
    import imageio_ffmpeg
    import mujoco
    from matplotlib import get_data_path
    from PIL import Image, ImageDraw, ImageFont

    from .viewer import ReplayCamera, describe_frame, draw_overlays, make_display_model

    if not frames or not isinstance(fps, int) or fps < 1:
        raise ValueError("Video export needs recorded frames and a positive integer frame rate")
    times = [float(frame["time_s"]) for frame in frames]
    if not all(isfinite(t) for t in times) or any(b < a for a, b in zip(times, times[1:])):
        raise ValueError("Recorded simulation times must be finite and ordered")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    width, view_height, height = 960, 544, 640
    display = make_display_model(model, side)
    data = mujoco.MjData(display)
    data.qpos[:] = frames[0]["qpos"]
    mujoco.mj_forward(display, data)
    camera = mujoco.MjvCamera()
    camera_track = ReplayCamera(camera, display, data, frames, side)
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    options.geomgroup[5] = 0
    options.sitegroup[:] = 0

    fonts = Path(get_data_path()) / "fonts/ttf"
    title_font = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 25)
    detail_font = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 17)
    canvas = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(canvas)
    duration = times[-1] - times[0]
    last_index = ceil(duration * fps)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        movie = Path(temporary) / "pickup.mp4"
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-f", "rawvideo",
            "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
            "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(movie),
        ]
        with mujoco.Renderer(display, height=view_height, width=width) as renderer, \
                Popen(command, stdin=PIPE) as encoder:
            for i in range(last_index + 1):
                t = min(times[-1], times[0] + i / fps)
                frame = frames[bisect_right(times, t + 1e-9) - 1]
                data.qpos[:] = frame["qpos"]
                data.time = frame["time_s"]
                mujoco.mj_forward(display, data)
                camera_track.update(t)
                renderer.update_scene(data, camera=camera, scene_option=options)
                draw_overlays(renderer.scene, display, data, frame, side)
                canvas.paste(Image.fromarray(renderer.render()), (0, 0))
                if frame["state"] not in ("navigate", "park"):
                    draw.rounded_rectangle((16, 14, 367, 49), radius=7, fill="#182330")
                    draw.ellipse((28, 27, 37, 36), fill="#19ced4")
                    draw.text((46, 20), "Measured pinch", font=detail_font, fill="white")
                    draw.line((201, 32, 213, 32), fill="#ff9d26", width=4)
                    draw.text((222, 20), "Planned point", font=detail_font, fill="white")
                draw.rectangle((0, view_height, width, height), fill="#182330")
                phase, detail = describe_frame(frame, frames[0])
                draw.text((24, view_height + 12), phase, font=title_font, fill="white")
                draw.text((24, view_height + 54), detail, font=detail_font, fill="#cddae5")
                draw.text((width - 24, view_height + 15), f"Maver X4  ·  {side} arm",
                          font=detail_font, fill="white", anchor="ra")
                draw.text((width - 24, view_height + 54), f"Simulation   {t - times[0]:.2f} s",
                          font=detail_font, fill="#cddae5", anchor="ra")
                pixels = canvas.tobytes()
                encoder.stdin.write(pixels)
            # Hold the recorded final pose briefly so the last caption is readable.
            for _ in range(round(0.75 * fps)):
                encoder.stdin.write(pixels)
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("FFmpeg failed to encode the MuJoCo replay")
        movie.replace(destination)
    return destination
