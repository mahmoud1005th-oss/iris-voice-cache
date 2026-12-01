import json, time, subprocess, os, sys, torch, soundfile as sf
os.makedirs("audio", exist_ok=True)
subprocess.run([sys.executable,"-m","pip","install","-q","--no-deps","voicetut-tts"],check=True)
from huggingface_hub import snapshot_download
from voicetut_tts import VoiceTutTTS
lines = json.load(open("lines.json", encoding="utf-8"))
IDX=[0,2,4,8]
log = {"torch": torch.__version__, "threads": torch.get_num_threads(), "runs": []}
base_dir = snapshot_download("mohammedaly22/VoiceTut-TTS")
refs = os.path.join(base_dir,"reference_speakers","references.json")
m = VoiceTutTTS.from_pretrained("masterofaudio2077/voicetut-egyptian-tashkeel", references=refs, device="cpu", dtype="float32", language="arz")
for spk in ["Hanan","Yasmin"]:
    for i,t in zip(IDX,lines):
        t1=time.time()
        try:
            w=m.synthesize(t, speaker=spk, language="arz", normalize=False, num_step=24)
            p=f"audio/vtf_{spk}_{i:02d}"
            sf.write(p+".wav", w.astype("float32"), 24000)
            subprocess.run(["ffmpeg","-loglevel","error","-y","-i",p+".wav","-c:a","libmp3lame","-b:a","64k",p+".mp3"],check=True)
            os.remove(p+".wav")
            log["runs"].append({"spk":spk,"i":i,"sec":round(time.time()-t1,1),"audio_s":round(len(w)/24000,1)})
        except Exception as e:
            log["runs"].append({"spk":spk,"i":i,"error":str(e)[:200]})
        json.dump(log,open("audio/timings7.json","w"),indent=1)
