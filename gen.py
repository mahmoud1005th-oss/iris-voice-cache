import json, time, subprocess, os, torch, soundfile as sf
os.makedirs("audio", exist_ok=True)
REF_TEXT = "أَهْلًا يَا صَاحْبِي، انْهَرْدَه هَنْذَاكِر الجَمْع والطَّرْح سَوَا، ومَتْقَلَقْش، هَنْخَلِّيهَا سَهْلَه."
subprocess.run(["edge-tts","--voice","ar-EG-ShakirNeural","--text",REF_TEXT,"--write-media","ref.mp3"],check=True)
subprocess.run(["ffmpeg","-loglevel","error","-y","-i","ref.mp3","-ac","1","-ar","24000","ref.wav"],check=True)
lines = json.load(open("lines.json", encoding="utf-8"))
log = {"torch": torch.__version__, "threads": torch.get_num_threads(), "lines": []}
from omnivoice import OmniVoice
t0 = time.time()
m = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cpu", dtype=torch.float32)
log["load_s"] = round(time.time()-t0, 1)
json.dump(log, open("audio/timings.json","w"), indent=1)
IDX=[0,2,4,8]
for i, t in zip(IDX, lines):
    t1 = time.time()
    try:
        a = m.generate(text=t, ref_audio="ref.wav", ref_text=REF_TEXT)
        sf.write(f"audio/clone3_{i:02d}.wav", a[0].astype("float32"), 24000)
        subprocess.run(["ffmpeg","-loglevel","error","-y","-i",f"audio/clone3_{i:02d}.wav","-c:a","libmp3lame","-b:a","64k",f"audio/clone3_{i:02d}.mp3"],check=True)
        os.remove(f"audio/clone3_{i:02d}.wav")
        log["lines"].append({"i": i, "sec": round(time.time()-t1, 1), "audio_s": round(len(a[0])/24000, 1)})
    except Exception as e:
        log["lines"].append({"i": i, "error": str(e)[:200]})
    json.dump(log, open("audio/timings.json","w"), indent=1)
