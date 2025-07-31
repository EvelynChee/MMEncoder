import glob
import multiprocessing
import subprocess
import os
import argparse

def convert(v):
    subprocess.check_call([
    'ffmpeg',
    '-n',
    '-i', v,
    '-acodec', 'pcm_s16le',
    '-ac','1',
    '-ar','16000',
    './AVE_Dataset/audio/' + '%s.wav' % v.split('/')[-1][:-4]])

def obtain_list():
    files = []
    txt = glob.glob("./AVE_Dataset/AVE" + '/*.mp4') # '/*.flac'
    for item in txt:
        files.append(item)
    return files

p = multiprocessing.Pool(32)
p.map(convert, obtain_list())
