import json, time, subprocess, os, sys, torch, soundfile as sf
os.makedirs("audio", exist_ok=True)
subprocess.run([sys.executable,"-m","pip","install","-q","--no-deps","voicetut-tts"],check=True)
from huggingface_hub import snapshot_download
from voicetut_tts import VoiceTutTTS
base_dir = snapshot_download("mohammedaly22/VoiceTut-TTS")
refs = os.path.join(base_dir,"reference_speakers","references.json")
m = VoiceTutTTS.from_pretrained("masterofaudio2077/voicetut-egyptian-tashkeel", references=refs, device="cpu", dtype="float32", language="arz")
import random, numpy as np
P = {
 "p1": ["يلّا يا صاحبي،"],
 "p2": ["النهارده هنحل مسأله جمع،","النهارده هنحل مَسْأَلَه جمع،"],
 "p3": ["وهتشوف إنها أسهل من اللي في دماغكْ."],
}
SEEDS = [1,2,3]
log = {"runs": []}
def gen(name, text, seed):
    t1=time.time()
    try:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        w=m.synthesize(text, speaker="Hanan", language="arz", normalize=False, num_step=24)
        p=f"audio/vtp_{name}_s{seed}"
        sf.write(p+".wav", w.astype("float32"), 24000)
        subprocess.run(["ffmpeg","-loglevel","error","-y","-i",p+".wav","-c:a","libmp3lame","-b:a","64k",p+".mp3"],check=True)
        log["runs"].append({"n":name,"seed":seed,"text":text,"sec":round(time.time()-t1,1),"dur":round(len(w)/24000,2)})
    except Exception as e:
        log["runs"].append({"n":name,"seed":seed,"error":str(e)[:200]})
    json.dump(log,open("audio/timings10.json","w"),ensure_ascii=False,indent=1)
for k,texts in P.items():
    for vi,t in enumerate(texts):
        for sd in SEEDS:
            gen(f"{k}{'abc'[vi]}", t, sd)
# stitched: seed 1 of each phrase, plain and tashkeel spelling for p2
sil = "audio/sil.wav"
subprocess.run(["ffmpeg","-loglevel","error","-y","-f","lavfi","-i","anullsrc=r=24000:cl=mono","-t","0.12",sil],check=True)
for tag,p2 in (("plain","p2a"),("tash","p2b")):
    for sd in SEEDS:
        parts=[f"audio/vtp_p1a_s{sd}.wav",f"audio/vtp_{p2}_s{sd}.wav",f"audio/vtp_p3a_s{sd}.wav"]
        if not all(os.path.exists(x) for x in parts): continue
        lst="audio/list.txt"
        open(lst,"w").write("".join(f"file '{os.path.basename(x)}'\nfile 'sil.wav'\n" for x in parts))
        subprocess.run(["ffmpeg","-loglevel","error","-y","-f","concat","-safe","0","-i",lst,"-c:a","libmp3lame","-b:a","64k",f"audio/vtp_stitch_{tag}_s{sd}.mp3"],check=True)
for f in os.listdir("audio"):
    if f.endswith(".wav") or f=="list.txt": os.remove(os.path.join("audio",f))
