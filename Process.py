import subprocess
from faster_whisper import WhisperModel
from scenedetect import VideoManager, SceneManager
from scenedetect.detectors import ContentDetector
from transformers import pipeline


##################################
# STEP 1 -Extract Audio
##################################

def get_video_duration(video_path):
    cmd = [
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", video_path
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return float(result.stdout)


def extract_audio(video_path, audio_path="audio.wav"):
    command = [
        "ffmpeg", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le",
        audio_path, "-y"
    ]
    subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return audio_path


##################################
# STEP 2 -Transcribe + Detect Language
##################################

def transcribe_and_detect_language(audio_path, total_duration):
    print("Loading Whisper model...")
    model = WhisperModel("medium", device="cpu", compute_type="int8")
    segments, info = model.transcribe(audio_path, beam_size=5)

    transcription = ""
    timestamps = []

    print(f"Starting Transcription (Total Duration: {total_duration:.2f}s)...")
    for segment in segments:
        transcription += segment.text + " "
        progress = (segment.end / total_duration) * 100
        print(f"Transcription Progress: {min(progress, 100):.2f}%", end="\r")
        timestamps.append({
            "start": segment.start,
            "end": segment.end,
            "text": segment.text
        })
    print("\nTranscription complete.")
    language = info.language
    return transcription, timestamps, language


##################################
# STEP 3 - Detect Scenes
##################################

def detect_scenes(video_path):
    print("Initializing Scene Detector...")
    video_manager = VideoManager([video_path])
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=30.0))

    video_manager.start()
    print("Detecting Scenes (this may take a while)...")
    scene_manager.detect_scenes(frame_source=video_manager, show_progress=True)

    scenes = scene_manager.get_scene_list()
    video_manager.stop()

    return scenes


##################################
# STEP 4 - Emotion/Viral Score
##################################


emotion_model = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=None
)


def score_text(text):
    if not text.strip():
        return 0

    result = emotion_model(text)[0]

    weights = {
        "joy": 1.2,
        "sadness": 0.5,
        "anger": 0.8,
        "fear": 1.0,
        "surprise": 1.5,
        "disgust": 0.7
    }

    score = 0
    for item in result:
        label = item["label"].lower()
        score += item["score"] * weights[label]

    return score


##################################
# STEP 5 - Match Scenes to Transcription
##################################

def get_transcript_for_scene(scene, timestamps):
    scene_start = scene[0].get_seconds()
    scene_end = scene[1].get_seconds()

    scene_text = ""
    for segment in timestamps:
        if segment["start"] >= scene_start and segment["end"] <= scene_end:
            scene_text += segment["text"] + " "

    return scene_text.strip()


def pick_best_clip(scenes, timestamps):
    best_scene = None
    best_score = 0

    total_scenes = len(scenes)
    print(f"Scoring {total_scenes} scenes...")

    for i, scene in enumerate(scenes):
        start = scene[0].get_seconds()
        end = scene[1].get_seconds()
        duration = end - start

        # Progress reporting
        print(f"Evaluating scene {i+1}/{total_scenes} (duration {duration:.1f}s)...", end="\r")

        # Logic Fix: Only pick clips between 30 and 70 seconds
        if duration < 30 or duration > 70:
            continue

        scene_text = get_transcript_for_scene(scene, timestamps)
        scene_score = score_text(scene_text)

        if scene_score > best_score:
            best_score = scene_score
            best_scene = (start, min(start + 60, end))

    print("\nBest clip selection complete.")
    return best_scene
                
            

##################################
#STEP 6 - Extract Clip
##################################


def extract_clip(video_path,start,end,output_path="viral_clip.mp4"):
    command=[
        "ffmpeg",
        "-i",video_path,
        "-ss",str(start),
        "-to",str(end),
        "-c","copy",
        output_path,
        "-y"
    ]
    subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    return output_path


##################################
# MAIN PIPELINE
##################################


def process_video(video_path):
    print(f"Starting Viral Video Processor for: {video_path}")

    print("Step 0: Getting Video Stats...")
    total_duration = get_video_duration(video_path)
    print(f"Video Duration: {total_duration:.2f}s")

    print("Step 1: Extracting Audio...")
    audio_path = extract_audio(video_path)

    print("Step 2: Transcribing + Detecting Language...")
    transcription, timestamps, language = transcribe_and_detect_language(audio_path, total_duration)
    print(f"Detected Language: {language}")

    print("Step 3: Detecting Scenes...")
    scenes = detect_scenes(video_path)
    print(f"Found {len(scenes)} scenes")

    print("Step 4: Picking Best Clip...")
    clip_result = pick_best_clip(scenes, timestamps)
    if not clip_result:
        print("Error: No suitable clip found (30-70 seconds).")
        return None

    start, end = clip_result
    print(f"Best Clip Found: {start:.2f}s - {end:.2f}s")

    print("Step 5: Extracting Clip...")
    output_path = extract_clip(video_path, start, end)
    print(f"Successfully saved viral clip to: {output_path}")

    return output_path


if __name__=="__main__":
    video_path="videoplaybackmarathi.mp4"
    process_video(video_path)
    







        