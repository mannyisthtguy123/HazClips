import gc
import inspect
import json
import os
import re
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import requests
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

# ==============================================================================
# CONFIGURATION (100% Local / ModelScope — Zero Hugging Face Tokens or Logins)
# ==============================================================================
PORT = int(os.getenv("HAZCLIPS_PORT", "5000"))
WORKSPACE = Path(os.getenv("HAZCLIPS_WORKSPACE", "workspace"))
MODELS_DIR = Path(os.getenv("HAZCLIPS_MODELS_DIR", "/workspace/models"))
WORKSPACE.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Model 1: Abliterated Story & Director LLM ("local" via transformers, or "ollama")
LLM_BACKEND = os.getenv("LLM_BACKEND", "local")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "huihui_ai/huihui-moe:23b")
LLM_MS_REPO = os.getenv("LLM_MS_REPO", "huihui-ai/Huihui-MoE-23B-A4B-abliterated")

# Model 2: Full-Body Character Sheet Generator (Ungated Qwen-Image)
IMAGE_MS_REPO = os.getenv("IMAGE_MS_REPO", "Qwen/Qwen-Image")

# Model 3: Unfiltered Video + Native Audio/Foley Engine (LTX Distilled Diffusers)
VIDEO_MS_REPO = os.getenv("VIDEO_MS_REPO", "hf-diffusers/LTX-2.3-Distilled-Diffusers")

# Model 4: Dedicated Hyper-Realistic Voice Design + Voice Clone Engine
VOICE_DESIGN_MS_REPO = os.getenv("VOICE_DESIGN_MS_REPO", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
VOICE_CLONE_MS_REPO = os.getenv("VOICE_CLONE_MS_REPO", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")

# Video Beat Parameters (3 beats x 10s = 30s per Clip — Tuned for 160GB VRAM)
BEAT_FPS = 24
BEAT_FRAMES = 241   # 10s at 24fps (must satisfy 8n + 1; use 121 for 5s fast tests)
VIDEO_WIDTH = 1024  # Divisible by 32
VIDEO_HEIGHT = 576  # Divisible by 32 (true 16:9 widescreen)
VIDEO_STEPS = 8     # Distilled checkpoint runs in 8 steps

# ==============================================================================
# APP & JOB STATE (WATCH CLAUSE REGISTRY)
# ==============================================================================
app = FastAPI(title="HazClips Studio Server")
app.mount("/workspace", StaticFiles(directory=str(WORKSPACE)), name="workspace")

JOBS: Dict[str, Dict[str, Any]] = {}
GPU_LOCK = threading.Lock()


def ensure_local_model(slot_name: str, ms_repo_id: str, job_id: Optional[str] = None) -> str:
    """Checks /workspace/models/<slot_name> first; pulls from ModelScope only if missing."""
    target_dir = MODELS_DIR / slot_name
    if target_dir.exists() and any(target_dir.iterdir()):
        return str(target_dir)

    if job_id:
        update_job(
            job_id,
            stage=f"DOWNLOADING {slot_name.upper()}",
            detail=f"Fetching {ms_repo_id} via ModelScope (no login required)...",
        )
    from modelscope.hub.snapshot_download import snapshot_download

    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=ms_repo_id,
        local_dir=str(target_dir),
        ignore_patterns=["*.msgpack", "*.h5", "original/*"],
    )
    return str(target_dir)


def free_vram(*objs):
    """Clears GPU memory cleanly between sequential model stages."""
    for o in objs:
        try:
            del o
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def update_job(job_id: str, **kwargs):
    if job_id in JOBS:
        JOBS[job_id].update(kwargs)


def run_ffmpeg(cmd: List[str]):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed:\n{proc.stderr[-600:]}")


def get_project_dir(project_id: str) -> Path:
    p = WORKSPACE / re.sub(r"[^a-zA-Z0-9_-]", "", project_id)
    (p / "chars").mkdir(parents=True, exist_ok=True)
    (p / "voices").mkdir(parents=True, exist_ok=True)
    (p / "clips").mkdir(parents=True, exist_ok=True)
    return p


def load_project_meta(project_id: str) -> Dict[str, Any]:
    meta_path = get_project_dir(project_id) / "meta.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    return {"project_id": project_id, "characters": {}}


def save_project_meta(project_id: str, meta: Dict[str, Any]):
    meta_path = get_project_dir(project_id) / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))


# ==============================================================================
# MODEL 1: ABLITERATED STORY & DIRECTOR LLM
# ==============================================================================
def call_abliterated_llm(system_prompt: str, user_prompt: str, job_id: Optional[str] = None) -> Dict[str, Any]:
    """Runs the abliterated LLM locally and enforces clean JSON output."""
    if LLM_BACKEND == "ollama":
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "system": system_prompt,
                "prompt": user_prompt,
                "format": "json",
                "stream": False,
                "options": {"temperature": 0.75, "num_ctx": 8192},
            },
            timeout=300,
        )
        resp.raise_for_status()
        raw = resp.json()["response"]
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        llm_dir = ensure_local_model("llm", LLM_MS_REPO, job_id)
        tok = AutoTokenizer.from_pretrained(llm_dir, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            llm_dir,
            torch_dtype=torch.bfloat16,
            device_map="cuda:0",
            local_files_only=True,
        )
        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tok([text], return_tensors="pt").to("cuda:0")
            out = model.generate(**inputs, max_new_tokens=2048, temperature=0.75, do_sample=True)
            raw = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        finally:
            free_vram(model, tok)

    # Strip any <think>...</think> reasoning tags before parsing JSON
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"LLM did not return valid JSON:\n{raw[:400]}")
    return json.loads(match.group(0))


# ==============================================================================
# MODEL 2: FULL-BODY CHARACTER SHEET GENERATOR (UNGATED QWEN-IMAGE)
# ==============================================================================
def render_character_sheets(characters: List[Dict[str, Any]], project_dir: Path, job_id: str):
    """Generates front+back turnaround cards (for UI) and clean crops (for video)."""
    from diffusers import DiffusionPipeline

    img_dir = ensure_local_model("image", IMAGE_MS_REPO, job_id)
    update_job(job_id, stage="LOADING CHARACTER DESIGNER", active_model="Qwen-Image (Local)", progress=25)
    pipe = DiffusionPipeline.from_pretrained(
        img_dir, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda:0")

    try:
        total = len(characters)
        for idx, char in enumerate(characters):
            update_job(
                job_id,
                stage=f"GENERATING SHEET {idx+1}/{total}",
                detail=f"Designing full-body turnaround for {char['name']}",
                progress=30 + int((idx / max(total, 1)) * 30),
            )
            sheet_prompt = (
                f"Character design turnaround sheet on warm off-white parchment background, "
                f"full body front view standing neutral on left and full body back view on right, "
                f"clean anime concept art linework, color palette swatches on bottom left, "
                f"top left label 'NAME: {char['name'].upper()}', 'ROLE: {char.get('role', 'CAST').upper()}', "
                f"character details: {char['visual_prompt']}. Ultra sharp, studio lighting, consistent outfit front and back."
            )
            img = pipe(
                prompt=sheet_prompt,
                width=1140,
                height=1472,
                num_inference_steps=28,
            ).images[0]

            cid = char["id"]
            sheet_path = project_dir / "chars" / f"{cid}_sheet.png"
            img.save(sheet_path)

            # Save a clean cropped figure reference (strips left-margin text/swatches so video doesn't hallucinate text)
            w, h = img.size
            clean_ref = img.crop((int(w * 0.18), int(h * 0.05), int(w * 0.96), int(h * 0.96)))
            clean_ref_path = project_dir / "chars" / f"{cid}_clean_ref.png"
            clean_ref.save(clean_ref_path)

            char["sheet_path"] = str(sheet_path)
            char["clean_ref_path"] = str(clean_ref_path)
            char["image_url"] = f"/{sheet_path.as_posix()}"
    finally:
        free_vram(pipe)


# ==============================================================================
# MODEL 4: VOICE DESIGN & CLONE RENDER ENGINE (NON-ROBOTIC HUMAN VOICES)
# ==============================================================================
def build_character_voice_anchors(characters: List[Dict[str, Any]], project_dir: Path, job_id: str):
    """Invents a bespoke, gritty/organic voice per character using Qwen3-TTS VoiceDesign."""
    from qwen_tts import Qwen3TTSModel

    vd_dir = ensure_local_model("voice_design", VOICE_DESIGN_MS_REPO, job_id)
    update_job(job_id, stage="DESIGNING CHARACTER VOICES", active_model="Qwen3-TTS VoiceDesign", progress=68)
    design_model = Qwen3TTSModel.from_pretrained(
        vd_dir, device_map="cuda:0", dtype=torch.bfloat16
    )
    try:
        for idx, char in enumerate(characters):
            update_job(
                job_id,
                detail=f"Synthesizing signature voice print for {char['name']}...",
                progress=70 + int((idx / max(len(characters), 1)) * 25),
            )
            seed_line = char.get(
                "voice_seed_line",
                "Keep your head down and watch the corners. Once we cross that line, there is no turning back.",
            )
            voice_instruct = char.get(
                "voice_profile",
                "Natural cinematic film actor voice, subtle breathiness, slightly raspy texture, unhurried realistic cadence, conversational dynamics, zero broadcast polish.",
            )
            wavs, sr = design_model.generate_voice_design(
                text=seed_line,
                language="English",
                instruct=voice_instruct,
            )
            voice_path = project_dir / "voices" / f"{char['id']}_anchor.wav"
            sf.write(str(voice_path), wavs[0], sr)

            char["voice_anchor_path"] = str(voice_path)
            char["voice_seed_line"] = seed_line
            char["voice_url"] = f"/{voice_path.as_posix()}"
    finally:
        free_vram(design_model)


def render_dialogue_lines(
    beats: List[Dict[str, Any]],
    char_lookup: Dict[str, Dict[str, Any]],
    out_dir: Path,
    job_id: str,
) -> Dict[int, Optional[Path]]:
    """Clones each character's exact locked voiceprint for their spoken dialogue lines."""
    from qwen_tts import Qwen3TTSModel

    beat_voice_tracks: Dict[int, Optional[Path]] = {1: None, 2: None, 3: None}
    has_dialogue = any(b.get("dialogue_text", "").strip() for b in beats)
    if not has_dialogue:
        return beat_voice_tracks

    vc_dir = ensure_local_model("voice_clone", VOICE_CLONE_MS_REPO, job_id)
    update_job(job_id, stage="RENDERING ACTED DIALOGUE", active_model="Qwen3-TTS Base (Clone)", progress=18)
    clone_model = Qwen3TTSModel.from_pretrained(
        vc_dir, device_map="cuda:0", dtype=torch.bfloat16
    )

    try:
        for b in beats:
            idx = b["beat_index"]
            text = b.get("dialogue_text", "").strip()
            speaker_name = b.get("speaker", "").strip().upper()
            if not text:
                continue

            matched_char = next(
                (c for c in char_lookup.values() if c["name"].upper() == speaker_name),
                next(iter(char_lookup.values())),
            )
            wavs, sr = clone_model.generate_voice_clone(
                text=text,
                language="English",
                ref_audio=matched_char["voice_anchor_path"],
                ref_text=matched_char["voice_seed_line"],
            )
            raw_wav = out_dir / f"beat_{idx}_voice_raw.wav"
            sf.write(str(raw_wav), wavs[0], sr)

            # Acoustic warmth + subtle room glue so dialogue sits inside the scene
            treated_wav = out_dir / f"beat_{idx}_voice.wav"
            run_ffmpeg([
                "ffmpeg", "-y", "-i", str(raw_wav),
                "-af", "highpass=f=85,acompressor=threshold=-18dB:ratio=3:attack=5:release=60,aecho=0.8:0.85:22:0.18,loudnorm=I=-16:TP=-1.5:LRA=11",
                str(treated_wav),
            ])
            beat_voice_tracks[idx] = treated_wav
    finally:
        free_vram(clone_model)

    return beat_voice_tracks


# ==============================================================================
# MODEL 3: UNFILTERED VIDEO + NATIVE AUDIO/FOLEY (LTX CHAINED 3x10s = 30s)
# ==============================================================================
def build_composite_reference(char_paths: List[str], out_path: Path) -> Image.Image:
    """Composes selected character plates cleanly into one 16:9 visual seed frame."""
    imgs = [Image.open(p).convert("RGB") for p in char_paths if Path(p).exists()]
    canvas = Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), (18, 20, 26))
    if not imgs:
        return canvas

    slot_w = VIDEO_WIDTH // len(imgs)
    for i, im in enumerate(imgs):
        im.thumbnail((slot_w, VIDEO_HEIGHT), Image.Resampling.LANCZOS)
        x = i * slot_w + (slot_w - im.width) // 2
        y = (VIDEO_HEIGHT - im.height) // 2
        canvas.paste(im, (x, y))
    canvas.save(out_path)
    return canvas


def extract_last_frame(video_path: Path, out_image: Path) -> Image.Image:
    run_ffmpeg([
        "ffmpeg", "-y", "-sseof", "-0.1", "-i", str(video_path),
        "-frames:v", "1", "-q:v", "2", str(out_image),
    ])
    return Image.open(out_image).convert("RGB").resize((VIDEO_WIDTH, VIDEO_HEIGHT))


def save_ltx_beat_with_audio(
    video_frames: Any,
    native_audio: Any,
    voice_wav: Optional[Path],
    out_mp4: Path,
    audio_sr: int = 24000,
):
    """Exports LTX frames + native foley, then sidechain-ducks foley under Qwen3-TTS voice."""
    tmp_dir = out_mp4.parent
    frames_dir = tmp_dir / f"{out_mp4.stem}_frames"
    frames_dir.mkdir(exist_ok=True)

    if isinstance(video_frames, torch.Tensor):
        arr = video_frames.detach().cpu().float().numpy()
        if arr.ndim == 5:
            arr = arr[0]
        if arr.max() <= 1.0:
            arr = (arr * 255).clip(0, 255).astype(np.uint8)
        frame_list = [Image.fromarray(f) for f in arr]
    elif isinstance(video_frames, np.ndarray):
        arr = video_frames[0] if video_frames.ndim == 5 else video_frames
        if arr.max() <= 1.0:
            arr = (arr * 255).clip(0, 255).astype(np.uint8)
        frame_list = [Image.fromarray(f) for f in arr]
    else:
        frame_list = video_frames[0] if isinstance(video_frames[0], list) else video_frames

    for i, frame in enumerate(frame_list):
        if not isinstance(frame, Image.Image):
            frame = Image.fromarray(np.asarray(frame, dtype=np.uint8))
        frame.save(frames_dir / f"f_{i:04d}.png")

    raw_vid = tmp_dir / f"{out_mp4.stem}_raw.mp4"
    run_ffmpeg([
        "ffmpeg", "-y", "-framerate", str(BEAT_FPS),
        "-i", str(frames_dir / "f_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        str(raw_vid),
    ])

    foley_wav = tmp_dir / f"{out_mp4.stem}_foley.wav"
    if native_audio is not None:
        a = native_audio.detach().cpu().float().numpy() if isinstance(native_audio, torch.Tensor) else np.asarray(native_audio, dtype=np.float32)
        while a.ndim > 2:
            a = a[0]
        if a.ndim == 2 and a.shape[0] <= 2 and a.shape[1] > 2:
            a = a.T
        sf.write(str(foley_wav), a, audio_sr)
    else:
        sf.write(str(foley_wav), np.zeros((BEAT_FRAMES * audio_sr // BEAT_FPS, 1), dtype=np.float32), audio_sr)

    if voice_wav and voice_wav.exists():
        run_ffmpeg([
            "ffmpeg", "-y",
            "-i", str(raw_vid),
            "-i", str(foley_wav),
            "-i", str(voice_wav),
            "-filter_complex",
            "[2:a]adelay=450|450,asplit=2[vox_sc][vox_mix];"
            "[1:a][vox_sc]sidechaincompress=threshold=0.03:ratio=5:attack=15:release=250[ducked_foley];"
            "[ducked_foley][vox_mix]amix=inputs=2:duration=first:dropout_transition=2,loudnorm=I=-14:TP=-1.0[aout]",
            "-map", "0:v:0", "-map", "[aout]",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
            str(out_mp4),
        ])
    else:
        run_ffmpeg([
            "ffmpeg", "-y", "-i", str(raw_vid), "-i", str(foley_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
            str(out_mp4),
        ])


def render_30s_clip_ltx(
    beats: List[Dict[str, Any]],
    selected_chars: List[Dict[str, Any]],
    voice_tracks: Dict[int, Optional[Path]],
    clip_dir: Path,
    clip_num: int,
    initial_frame: Optional[Image.Image],
    job_id: str,
) -> Path:
    """Chains 3 x 10s LTX beats into one continuous 30s clip with native foley + voice."""
    from diffusers import LTX2ImageToVideoPipeline

    try:
        from diffusers.pipelines.ltx2.utils import DISTILLED_SIGMA_VALUES
    except ImportError:
        DISTILLED_SIGMA_VALUES = None

    vid_dir = ensure_local_model("video", VIDEO_MS_REPO, job_id)
    update_job(job_id, stage="LOADING LTX VIDEO+AUDIO", active_model="LTX Audio-Video DiT", progress=30)
    pipe = LTX2ImageToVideoPipeline.from_pretrained(
        vid_dir, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda:0")

    is_distilled = "distilled" in VIDEO_MS_REPO.lower()
    call_sig = inspect.signature(pipe.__call__).parameters

    beat_files: List[Path] = []
    beat_status = {1: "pending", 2: "pending", 3: "pending"}

    if initial_frame is not None:
        current_seed_img = initial_frame
    else:
        ref_paths = [c["clean_ref_path"] for c in selected_chars]
        current_seed_img = build_composite_reference(ref_paths, clip_dir / "cast_seed.png")

    cast_identity_lock = " ".join(
        [f"{c['name']} ({c['visual_prompt']})." for c in selected_chars]
    )

    try:
        for b in beats:
            idx = b["beat_index"]
            beat_status[idx] = "active"
            update_job(
                job_id,
                stage=f"CLIP {clip_num} // RENDERING BEAT {idx}/3",
                detail=b["visual_action"][:95],
                clip_num=clip_num,
                beat_updates=dict(beat_status),
                progress=32 + (idx - 1) * 20,
            )

            ltx_prompt = (
                f"Cinematic 35mm anime-realism film shot. Consistent cast identity: {cast_identity_lock} "
                f"Action & Camera: {b['visual_action']} "
                f"Environmental Sound & Foley: {b.get('sound_fx', 'cinematic ambient atmosphere, realistic footsteps and cloth rustle')}."
            )
            if b.get("dialogue_text"):
                ltx_prompt += f" Character speaks with matching expressive lip movement: \"{b['dialogue_text']}\""

            pipe_kwargs: Dict[str, Any] = {
                "image": current_seed_img,
                "prompt": ltx_prompt,
                "negative_prompt": "blurry, distorted face, extra limbs, floating text, watermark, robotic stiff movement",
                "width": VIDEO_WIDTH,
                "height": VIDEO_HEIGHT,
                "num_frames": BEAT_FRAMES,
                "num_inference_steps": VIDEO_STEPS,
                "frame_rate": float(BEAT_FPS),
                "return_dict": False,
            }
            if is_distilled and DISTILLED_SIGMA_VALUES is not None and "sigmas" in call_sig:
                pipe_kwargs["sigmas"] = DISTILLED_SIGMA_VALUES
                pipe_kwargs["guidance_scale"] = 1.0

            output = pipe(**pipe_kwargs)
            video_frames, native_audio = output[0], (output[1] if len(output) > 1 else None)

            audio_sr = 24000
            if hasattr(pipe, "vocoder") and hasattr(pipe.vocoder, "config"):
                audio_sr = getattr(pipe.vocoder.config, "output_sampling_rate", 24000)

            beat_mp4 = clip_dir / f"clip{clip_num}_beat{idx}.mp4"
            save_ltx_beat_with_audio(
                video_frames=video_frames,
                native_audio=native_audio,
                voice_wav=voice_tracks.get(idx),
                out_mp4=beat_mp4,
                audio_sr=audio_sr,
            )
            beat_files.append(beat_mp4)

            current_seed_img = extract_last_frame(beat_mp4, clip_dir / f"clip{clip_num}_beat{idx}_tail.png")

            beat_status[idx] = "done"
            update_job(job_id, beat_updates=dict(beat_status), progress=32 + idx * 20)
    finally:
        free_vram(pipe)

    update_job(job_id, stage=f"STITCHING CLIP {clip_num} (30s)", active_model="FFmpeg", progress=94)
    concat_txt = clip_dir / f"clip{clip_num}_concat.txt"
    concat_txt.write_text("\n".join([f"file '{f.resolve()}'" for f in beat_files]))

    clip_out = clip_dir / f"clip_{clip_num}.mp4"
    run_ffmpeg([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(concat_txt),
        "-c:v", "libx264", "-crf", "18", "-c:a", "aac", "-b:a", "192k",
        str(clip_out),
    ])
    return clip_out


# ==============================================================================
# BACKGROUND WORKER PIPELINES
# ==============================================================================
def worker_generate_cast(job_id: str, project_id: str, prompt: str, count: int):
    with GPU_LOCK:
        try:
            project_dir = get_project_dir(project_id)
            update_job(job_id, stage="WRITING CAST & VOICE BLUEPRINTS", active_model="Abliterated LLM", progress=10)

            sys_prompt = (
                "You are an unfiltered film director and character designer. Return ONLY valid JSON with keys:\n"
                "- characters: array of objects, each with: name, role, mood, visual_prompt (detailed clothing, hair, body build, colors for front/back concept sheet), "
                "voice_profile (detailed natural human vocal texture: pitch, rasp, breathiness, accent, realistic imperfections, NEVER mention AI), "
                "voice_seed_line (a dramatic 15-word spoken line showing their personality)\n"
                "- clip1_suggested_prompt: concise 3-beat action summary for the first 30 seconds\n"
                "- clip2_suggested_prompt: concise 3-beat escalation summary for the second 30 seconds"
            )
            plan = call_abliterated_llm(
                sys_prompt,
                f"Create exactly {count} distinct characters and a 2-part 60-second story arc for this concept:\n{prompt}",
                job_id=job_id,
            )

            chars = []
            for raw_c in plan["characters"][:count]:
                cid = "char_" + uuid.uuid4().hex[:6]
                chars.append({"id": cid, **raw_c})

            render_character_sheets(chars, project_dir, job_id)
            build_character_voice_anchors(chars, project_dir, job_id)

            meta = load_project_meta(project_id)
            meta["story_prompt"] = prompt
            for c in chars:
                meta["characters"][c["id"]] = c
            save_project_meta(project_id, meta)

            update_job(
                job_id,
                status="complete",
                stage="CAST & VOICES READY",
                detail=f"Generated {len(chars)} turnaround sheets + custom voice anchors",
                active_model="VRAM: FREE",
                progress=100,
                result={
                    "characters": chars,
                    "clip1_suggested_prompt": plan.get("clip1_suggested_prompt", ""),
                    "clip2_suggested_prompt": plan.get("clip2_suggested_prompt", ""),
                },
            )
        except Exception as e:
            free_vram()
            update_job(job_id, status="error", error=str(e))


def worker_add_character(job_id: str, project_id: str, description: str):
    with GPU_LOCK:
        try:
            project_dir = get_project_dir(project_id)
            update_job(job_id, stage="DESIGNING NEW CHARACTER", active_model="Abliterated LLM", progress=15)

            sys_prompt = (
                "Return ONLY valid JSON with a single object having keys: "
                "name, role, mood, visual_prompt, voice_profile, voice_seed_line."
            )
            raw_c = call_abliterated_llm(
                sys_prompt,
                f"Design this character for a film turnaround sheet:\n{description}",
                job_id=job_id,
            )
            char = {"id": "char_" + uuid.uuid4().hex[:6], **raw_c}

            render_character_sheets([char], project_dir, job_id)
            build_character_voice_anchors([char], project_dir, job_id)

            meta = load_project_meta(project_id)
            meta["characters"][char["id"]] = char
            save_project_meta(project_id, meta)

            update_job(
                job_id,
                status="complete",
                stage="CHARACTER ADDED",
                detail=f"{char['name']} sheet & custom voice ready",
                active_model="VRAM: FREE",
                progress=100,
                result={"character": char},
            )
        except Exception as e:
            free_vram()
            update_job(job_id, status="error", error=str(e))


def worker_generate_clip(
    job_id: str,
    project_id: str,
    clip_num: int,
    prompt: str,
    character_ids: List[str],
    chain_from_clip1: bool,
):
    with GPU_LOCK:
        try:
            project_dir = get_project_dir(project_id)
            clip_dir = project_dir / "clips" / f"clip_{clip_num}"
            clip_dir.mkdir(parents=True, exist_ok=True)

            meta = load_project_meta(project_id)
            selected_chars = [meta["characters"][cid] for cid in character_ids if cid in meta["characters"]]
            if not selected_chars:
                raise ValueError("No valid character IDs found for this project.")

            update_job(job_id, stage="DIRECTING 3x10s BEATS", active_model="Abliterated LLM", progress=10)
            cast_summary = ", ".join([f"{c['name']} ({c['role']})" for c in selected_chars])
            sys_prompt = (
                "You are a film director breaking a 30-second scene into exactly 3 continuous 10-second beats. "
                "Return ONLY valid JSON: {\"beats\": [{\"beat_index\": 1, \"visual_action\": \"camera move + action\", "
                "\"sound_fx\": \"ambient noise, foley, impacts\", \"speaker\": \"CHARACTER NAME or empty\", "
                "\"dialogue_text\": \"short natural spoken line (max 15 words) or empty\"}, ...]}"
            )
            beat_plan = call_abliterated_llm(
                sys_prompt,
                f"Active Cast: {cast_summary}\nClip {clip_num} Scene Direction:\n{prompt}",
                job_id=job_id,
            )
            beats = beat_plan["beats"][:3]

            char_lookup = {c["id"]: c for c in selected_chars}
            voice_tracks = render_dialogue_lines(beats, char_lookup, clip_dir, job_id)

            initial_frame = None
            clip1_path = project_dir / "clips" / "clip_1" / "clip_1.mp4"
            if clip_num == 2 and chain_from_clip1 and clip1_path.exists():
                initial_frame = extract_last_frame(clip1_path, clip_dir / "clip1_bridge_frame.png")

            clip_out = render_30s_clip_ltx(
                beats=beats,
                selected_chars=selected_chars,
                voice_tracks=voice_tracks,
                clip_dir=clip_dir,
                clip_num=clip_num,
                initial_frame=initial_frame,
                job_id=job_id,
            )

            update_job(
                job_id,
                status="complete",
                stage=f"CLIP {clip_num} COMPLETE (30s)",
                detail="Video, foley SFX, and custom character voices muxed.",
                active_model="VRAM: FREE",
                progress=100,
                result={"video_url": f"/{clip_out.as_posix()}"},
            )
        except Exception as e:
            free_vram()
            update_job(job_id, status="error", error=str(e))


def worker_export_master(job_id: str, project_id: str):
    try:
        project_dir = get_project_dir(project_id)
        c1 = project_dir / "clips" / "clip_1" / "clip_1.mp4"
        c2 = project_dir / "clips" / "clip_2" / "clip_2.mp4"
        if not (c1.exists() and c2.exists()):
            raise FileNotFoundError("Both Clip 1 and Clip 2 must be rendered first.")

        update_job(job_id, stage="MASTERING 60s VIDEO", active_model="FFmpeg", progress=50)
        concat_txt = project_dir / "clips" / "master_concat.txt"
        concat_txt.write_text(f"file '{c1.resolve()}'\nfile '{c2.resolve()}'\n")

        master_out = project_dir / "hazclips_60s_master.mp4"
        run_ffmpeg([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", str(concat_txt),
            "-c:v", "libx264", "-crf", "17", "-af", "loudnorm=I=-14:TP=-1.0",
            "-c:a", "aac", "-b:a", "192k",
            str(master_out),
        ])

        update_job(
            job_id,
            status="complete",
            stage="01:00 MASTER READY",
            detail="Final 60-second film exported.",
            active_model="VRAM: FREE",
            progress=100,
            result={"master_url": f"/{master_out.as_posix()}"},
        )
    except Exception as e:
        update_job(job_id, status="error", error=str(e))


# ==============================================================================
# REST & WATCH CLAUSE ENDPOINTS
# ==============================================================================
class CastRequest(BaseModel):
    project_id: str
    prompt: str
    count: int = 2


class AddCharRequest(BaseModel):
    project_id: str
    description: str


class ClipRequest(BaseModel):
    project_id: str
    clip_num: int
    prompt: str
    character_ids: List[str]
    chain_from_clip1: bool = False


class MasterRequest(BaseModel):
    project_id: str


def spawn_job(target_fn, *args) -> Dict[str, str]:
    job_id = uuid.uuid4().hex[:10]
    JOBS[job_id] = {
        "status": "running",
        "stage": "QUEUED",
        "detail": "Waiting for GPU lock...",
        "active_model": "INIT",
        "progress": 5,
        "result": None,
        "error": None,
    }
    threading.Thread(target=target_fn, args=(job_id, *args), daemon=True).start()
    return {"job_id": job_id}


@app.get("/")
def serve_ui():
    return FileResponse("index.html")


@app.get("/watch/{job_id}")
def watch_job(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job ID not found")
    return JOBS[job_id]


@app.post("/api/generate_cast")
def api_generate_cast(req: CastRequest):
    return spawn_job(worker_generate_cast, req.project_id, req.prompt, req.count)


@app.post("/api/add_character")
def api_add_character(req: AddCharRequest):
    return spawn_job(worker_add_character, req.project_id, req.description)


@app.post("/api/generate_clip")
def api_generate_clip(req: ClipRequest):
    return spawn_job(
        worker_generate_clip,
        req.project_id,
        req.clip_num,
        req.prompt,
        req.character_ids,
        req.chain_from_clip1,
    )


@app.post("/api/export_master")
def api_export_master(req: MasterRequest):
    return spawn_job(worker_export_master, req.project_id)


if __name__ == "__main__":
    print(f"HazClips Studio booting on http://0.0.0.0:{PORT}")
    uvicorn.run(app, host="0.0.0.0", port=PORT)