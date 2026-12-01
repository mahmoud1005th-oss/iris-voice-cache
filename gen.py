import json, time, subprocess, os, sys, torch, soundfile as sf
os.makedirs("audio", exist_ok=True)
subprocess.run([sys.executable,"-m","pip","install","-q","--no-deps","voicetut-tts"],check=True)
from huggingface_hub import snapshot_download
from voicetut_tts import VoiceTutTTS
lines = json.load(open("lines.json", encoding="utf-8"))
IDX=[0,2,4,8]
log = {"torch": torch.__version__, "threads": torch.get_num_threads(), "runs": []}
def save(tag,i,w):
    p=f"audio/{tag}_{i:02d}"
    sf.write(p+".wav", w.astype("float32"), 24000)
    subprocess.run(["ffmpeg","-loglevel","error","-y","-i",p+".wav","-c:a","libmp3lame","-b:a","64k",p+".mp3"],check=True)
    os.remove(p+".wav")
base_dir = snapshot_download("mohammedaly22/VoiceTut-TTS")
refs = os.path.join(base_dir,"reference_speakers","references.json")
for tag,repo,variants in [("vt","mohammedaly22/VoiceTut-TTS",[("",True)]),
                          ("vtt","masterofaudio2077/voicetut-egyptian-tashkeel",[("v",False),("p",True)])]:
    try:
        t0=time.time()
        m = VoiceTutTTS.from_pretrained(repo, references=refs, device="cpu", dtype="float32", language="arz")
        log["runs"].append({"model":repo,"load_s":round(time.time()-t0,1)})
    except Exception as e:
        log["runs"].append({"model":repo,"load_error":str(e)[:300]}); json.dump(log,open("audio/timings6.json","w"),indent=1); continue
    for suf,norm in variants:
        for i,t in zip(IDX,lines):
            t1=time.time()
            try:
                w=m.synthesize(t, speaker="Ahmed", language="arz", normalize=norm, num_step=24)
                save(f"{tag}{suf}",i,w)
                log["runs"].append({"tag":tag+suf,"i":i,"sec":round(time.time()-t1,1),"audio_s":round(len(w)/24000,1)})
            except Exception as e:
                log["runs"].append({"tag":tag+suf,"i":i,"error":str(e)[:200]})
            json.dump(log,open("audio/timings6.json","w"),indent=1)
