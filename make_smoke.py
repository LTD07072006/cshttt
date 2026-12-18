from pathlib import Path
import shutil
root=Path('tmp_train_smoke')
if root.exists(): shutil.rmtree(root)
src=next(Path(r'D:\cshttt\DATA\speech_commands_v0.02\yes').glob('*.wav'))
labels=['yes','no','up','down','left','right','on','off','stop','go','maybe','unknownword']
for label in labels:
    d=root/label; d.mkdir(parents=True,exist_ok=True)
    for i in range(3): shutil.copy2(src,d/f'{label}_nohash_{i}.wav')
(root/'validation_list.txt').write_text('yes/yes_nohash_0.wav\nno/no_nohash_0.wav\n',encoding='utf-8')
(root/'testing_list.txt').write_text('up/up_nohash_0.wav\ndown/down_nohash_0.wav\n',encoding='utf-8')
print('training files',sum(1 for p in root.glob('*/*.wav'))-4)
