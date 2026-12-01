import json, time, subprocess, os, sys, torch, soundfile as sf
os.makedirs("audio", exist_ok=True)
subprocess.run([sys.executable,"-m","pip","install","-q","--no-deps","voicetut-tts"],check=True)
from huggingface_hub import snapshot_download
from voicetut_tts import VoiceTutTTS
base_dir = snapshot_download("mohammedaly22/VoiceTut-TTS")
refs = os.path.join(base_dir,"reference_speakers","references.json")
m = VoiceTutTTS.from_pretrained("masterofaudio2077/voicetut-egyptian-tashkeel", references=refs, device="cpu", dtype="float32", language="arz")
TAIL = " هنحل مسأله جمع، وهتشوف إنها أسهل من اللي في دماغكْ."
V = {"a":"يلّا يا صاحبي، النهارده","b":"يلّا يا صاحبي، النَّهارْدَه","c":"يلّا يا صاحبي، النَّهَارْدَه","d":"يلّا يا صاحبي، إنّهارده"}
log = {"runs": []}
for k,pre in V.items():
    t1=time.time()
    try:
        w=m.synthesize(pre+TAIL, speaker="Hanan", language="arz", normalize=False, num_step=24)
        p=f"audio/vth_{k}"
        sf.write(p+".wav", w.astype("float32"), 24000)
        subprocess.run(["ffmpeg","-loglevel","error","-y","-i",p+".wav","-c:a","libmp3lame","-b:a","64k",p+".mp3"],check=True)
        os.remove(p+".wav")
        log["runs"].append({"v":k,"text":pre,"sec":round(time.time()-t1,1)})
    except Exception as e:
        log["runs"].append({"v":k,"error":str(e)[:200]})
    json.dump(log,open("audio/timings8.json","w"),ensure_ascii=False,indent=1)
