import json, time, subprocess, os, sys, torch, soundfile as sf
os.makedirs("audio", exist_ok=True)
subprocess.run([sys.executable,"-m","pip","install","-q","--no-deps","voicetut-tts"],check=True)
from huggingface_hub import snapshot_download
from voicetut_tts import VoiceTutTTS
base_dir = snapshot_download("mohammedaly22/VoiceTut-TTS")
refs = os.path.join(base_dir,"reference_speakers","references.json")
m = VoiceTutTTS.from_pretrained("masterofaudio2077/voicetut-egyptian-tashkeel", references=refs, device="cpu", dtype="float32", language="arz")
PRE = "يلّا يا صاحبي، النهارده هنحل "
REST = " جمع، وهتشوف إنها أسهل من اللي في دماغكْ."
V = {"a":"مَسْأَلَه","b":"مَسْأَلَهْ","c":"مسئله","d":"مَسْأَلِه"}
log = {"runs": []}
for k,wd in V.items():
    pre=wd
    t1=time.time()
    try:
        w=m.synthesize(PRE+wd+REST, speaker="Hanan", language="arz", normalize=False, num_step=24)
        p=f"audio/vtm_{k}"
        sf.write(p+".wav", w.astype("float32"), 24000)
        subprocess.run(["ffmpeg","-loglevel","error","-y","-i",p+".wav","-c:a","libmp3lame","-b:a","64k",p+".mp3"],check=True)
        os.remove(p+".wav")
        log["runs"].append({"v":k,"text":pre,"sec":round(time.time()-t1,1)})
    except Exception as e:
        log["runs"].append({"v":k,"error":str(e)[:200]})
    json.dump(log,open("audio/timings9.json","w"),ensure_ascii=False,indent=1)
