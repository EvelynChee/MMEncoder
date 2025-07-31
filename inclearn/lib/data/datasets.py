import collections
import glob
import logging
import math
import pickle
import os
import warnings
from PIL import Image
import pandas as pd
import numpy as np
import librosa
import soundfile as sf
from scipy import signal
from copy import deepcopy
import random
from einops import rearrange
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import datasets, transforms
from .fbank import fbank

logger = logging.getLogger(__name__)


class AVE(Dataset):
    TYPE = 'CIL'
    CLASS_ORDER = [
        [ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27],
        [26, 19, 24,  2,  8, 13, 10,  6, 15, 18, 14, 21, 12, 23, 11,  5,  0, 20,  4, 22,  9,  7, 16,  3, 27, 17, 25,  1],
        [21,  9,  2, 25, 23, 16,  6, 22,  0,  7, 20, 13, 24, 27, 18, 17, 26, 12,  4, 11, 10,  5,  3,  1, 14,  8, 19, 15]
    ]    
    N_CLASSES = 28
    N_TASKS = 7
    N_CLASSES_PER_TASK = 4
    
    def __init__(self, args, task_id, modalities, train=True, augment=False):
        
        self.args = args
        self.root = args["data_path"]
        self.interval = 9
        self.augment = augment
        self.modalities = modalities

        start_class = self.N_CLASSES_PER_TASK * task_id[1]
        end_class = self.N_CLASSES_PER_TASK * (1 + task_id[1])
        classes = self.CLASS_ORDER[task_id[0]][start_class:end_class]
                
        self.split = 'train' if train else 'test'
        
        all_classId_vid_dict = np.load(
            os.path.join(self.root, 'all_classId_vid_dict.npy'), allow_pickle=True
        ).item()[self.split]
        
        self.samples = []
        self.targets = []
        for idx in range(start_class, end_class):
            class_idx = self.CLASS_ORDER[task_id[0]][idx]
            vids = all_classId_vid_dict[class_idx]
            for vid in vids:
                self.targets.append(idx)
                self.samples.append((vid, len(glob.glob(f"{self.root}/AVE_Dataset/rgb/{vid}/frame_*.jpg"))))
        self.targets = np.array(self.targets)

        self.audio_samplerate = 16000

        from mmaction.utils import register_all_modules    
        register_all_modules()

        from mmengine.dataset.base_dataset import Compose        
        from .pipeline import Collect, Normalize3D     

        from mmengine.logging import MMLogger
        MMLogger.get_current_instance().setLevel(logging.CRITICAL)

        clip_len, frame_interval = 16, 4
        mean, std = [123.675, 116.28, 103.53], [58.395, 57.12, 57.375]
                    
        if augment and train:
            self.visual_pipeline = Compose([
                {'type': 'SampleFrames', 'clip_len': clip_len, 'frame_interval': frame_interval, 'num_clips': 1},
                {'type': 'RawFrameDecode'},
                {'type': 'Resize', 'scale': (-1, 256)},
                {'type': 'RandomCrop', 'size': 224},
                {'type': 'Flip', 'flip_ratio': 0.5},
                {'type': 'Normalize3D', 'mean': mean, 'std': std, 'to_rgb': False},
                {'type': 'FormatShape', 'input_format': 'NCTHW'},
                {'type': 'Collect', 'keys': ['imgs'], 'meta_keys': []},
                {'type': 'ToTensor', 'keys': ['imgs']}
            ])
        else:
            self.visual_pipeline = Compose([
                {'type': 'SampleFrames', 'clip_len': clip_len, 'frame_interval': frame_interval, 'num_clips': 1, 'test_mode': True},
                {'type': 'RawFrameDecode'},
                {'type': 'Resize', 'scale': (-1, 256)},
                {'type': 'CenterCrop', 'crop_size': 224},
                {'type': 'Flip', 'flip_ratio': 0},
                {'type': 'Normalize3D', 'mean': mean, 'std': std, 'to_rgb': False},
                {'type': 'FormatShape', 'input_format': 'NCTHW'},
                {'type': 'Collect', 'keys': ['imgs'], 'meta_keys': []},
                {'type': 'ToTensor', 'keys': ['imgs']}
            ])

        self.task_id = np.ones(len(self.targets), dtype=int) * task_id[1]

        self.past_logits = None
        
    def __len__(self):
        return len(self.samples)        
        
    def __getitem__(self, index):
        output = {}

        if 'visual' in self.modalities:
            video_path = f"{self.root}/AVE_Dataset/rgb/{self.samples[index][0]}"
            video_dict = dict(
                frame_dir=video_path,
                total_frames=self.samples[index][1],
                label=-1,
                start_index=1,
                filename_tmpl='frame_{:010}.jpg',
                modality='RGB')
            video_data = self.visual_pipeline(video_dict)
            
            output['visual'] = video_data['imgs'].squeeze(0)

        if 'audio' in self.modalities:
            audio_path = f"{self.root}/AVE_Dataset/audio/{self.samples[index][0]}.wav"
            waveform, sr = sf.read(audio_path)
            waveform = waveform - waveform.mean()

            waveform = torch.Tensor(waveform).unsqueeze(dim=0)

            fbank_tensor = fbank(waveform, htk_compat=True, sample_frequency=sr, use_energy=False,
                                 window_type='hanning', num_mel_bins=128, dither=0.0, frame_shift=10)

            p = 1024 - len(fbank_tensor)
            if p > 0:
                m = torch.nn.ZeroPad2d((0, 0, 0, p))
                fbank_tensor = m(fbank_tensor)
            elif p < 0:
                fbank_tensor = fbank_tensor[:1024, :]
            fbank_tensor = (fbank_tensor + 4.2677393) / (4.5689974 * 2)
            fbank_tensor = fbank_tensor.unsqueeze(dim=0)
            

            output['audio'] = fbank_tensor
       
        output['target'] = self.targets[index]
        output['task_id'] = self.task_id[index]
        
        if self.past_logits is not None:
            output['past_logits'] = self.past_logits[index]

        return output

    def resample(self, index):
        self.samples = [self.samples[i] for i in index]
        self.targets = self.targets[index]  
        self.task_id = self.task_id[index]
        
        if self.past_logits is not None:
            self.past_logits = self.past_logits[index]

    def join(self, dataset):
        assert isinstance(dataset, type(self))
        
        if self.past_logits is not None or dataset.past_logits is not None:
            if self.past_logits is None:
                dim = dataset.past_logits.shape[1]
                self.past_logits = np.empty((len(self.samples),dim))
                self.past_logits.fill(np.nan)
            elif dataset.past_logits is None:
                dim = self.past_logits.shape[1]
                dataset.past_logits = np.empty((len(dataset.samples),dim))
                dataset.past_logits.fill(np.nan)
            
            self.past_logits = np.concatenate([self.past_logits, dataset.past_logits]).astype(np.float32)            
        
        self.samples = self.samples + dataset.samples
        self.targets = np.concatenate([self.targets, dataset.targets])
        
        self.task_id = np.concatenate([self.task_id, dataset.task_id])


class UESTC_MMEA(Dataset):
    TYPE = 'CIL'
    CLASS_ORDER = [
        [ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
        [26, 14, 23,  4, 11, 25, 31, 10, 29,  5,  6,  9, 17, 22, 24, 19, 13,  1, 21, 16,  8,  3, 27, 28, 15, 30,  0,  7, 12, 18, 20,  2],
        [22, 20,  2, 14, 23, 28,  8,  6, 15, 29, 10, 21, 13, 30, 12, 27, 11,  5,  0, 24, 18,  4, 19, 26,  9,  7, 16,  3, 31, 17, 25,  1]
    ]    
    N_CLASSES = 32
    N_TASKS = 8
    N_CLASSES_PER_TASK = 4
    
    def __init__(self, args, task_id, modalities, train=True, augment=False):
        
        self.args = args
        self.root = args["data_path"]
        self.augment = augment
        self.modalities = modalities
        
        start_class = self.N_CLASSES_PER_TASK * task_id[1]
        end_class = self.N_CLASSES_PER_TASK * (1 + task_id[1])
        classes = self.CLASS_ORDER[task_id[0]][start_class:end_class]
                
        self.split = 'train' if train else 'test'
        
        all_classId_vid_list = [x.strip().split(' ') for x in open(f"{self.root}/UESTC-MMEA-CL/{self.split}.txt")]
        all_classId_vid_list = [item for item in all_classId_vid_list if int(item[1]) >= 3]

        all_classId_vid_dict = {}
        for t in all_classId_vid_list:
            if int(t[-1]) not in all_classId_vid_dict:
                all_classId_vid_dict[int(t[-1])] = []
            all_classId_vid_dict[int(t[-1])].append(t[0].replace("yourdataset_path/data/", ''))
                
        self.samples = []
        self.targets = []
        for idx in range(start_class, end_class):
            class_idx = self.CLASS_ORDER[task_id[0]][idx]
            vids = all_classId_vid_dict[class_idx]
            for vid in vids:
                self.targets.append(idx)
                self.samples.append((vid, len(glob.glob(f"{self.root}/UESTC-MMEA-CL/rgb/{vid}/frame_*.jpg"))))
        self.targets = np.array(self.targets)

        self._imu_mean = torch.tensor(np.loadtxt(f"{self.root}/normalization_params_STFT_feats78_seqlen599_mean.csv"), dtype=torch.float32)
        self._imu_std = torch.tensor(np.loadtxt(f"{self.root}/normalization_params_STFT_feats78_seqlen599_std.csv"), dtype=torch.float32)

        from mmaction.utils import register_all_modules    
        register_all_modules()

        from mmengine.dataset.base_dataset import Compose        
        from .pipeline import Collect, Normalize3D     

        from mmengine.logging import MMLogger
        MMLogger.get_current_instance().setLevel(logging.CRITICAL)

        clip_len, frame_interval = 16, 4
        mean, std = [123.675, 116.28, 103.53], [58.395, 57.12, 57.375]
                    
        if augment and train:
            self.visual_pipeline = Compose([
                {'type': 'SampleFrames', 'clip_len': clip_len, 'frame_interval': frame_interval, 'num_clips': 1},
                {'type': 'RawFrameDecode'},
                {'type': 'Resize', 'scale': (-1, 256)},
                {'type': 'RandomCrop', 'size': 224},
                {'type': 'Flip', 'flip_ratio': 0.5},
                {'type': 'Normalize3D', 'mean': mean, 'std': std, 'to_rgb': False},
                {'type': 'FormatShape', 'input_format': 'NCTHW'},
                {'type': 'Collect', 'keys': ['imgs'], 'meta_keys': []},
                {'type': 'ToTensor', 'keys': ['imgs']}
            ])
        else:
            self.visual_pipeline = Compose([
                {'type': 'SampleFrames', 'clip_len': clip_len, 'frame_interval': frame_interval, 'num_clips': 1, 'test_mode': True},
                {'type': 'RawFrameDecode'},
                {'type': 'Resize', 'scale': (-1, 256)},
                {'type': 'CenterCrop', 'crop_size': 224},
                {'type': 'Flip', 'flip_ratio': 0},
                {'type': 'Normalize3D', 'mean': mean, 'std': std, 'to_rgb': False},
                {'type': 'FormatShape', 'input_format': 'NCTHW'},
                {'type': 'Collect', 'keys': ['imgs'], 'meta_keys': []},
                {'type': 'ToTensor', 'keys': ['imgs']}
            ])

            
        self.task_id = np.ones(len(self.targets), dtype=int) * task_id[1]

        self.past_logits = None
        
    def __len__(self):
        return len(self.samples)        
        
    def __getitem__(self, index):
        output = {}

        if 'visual' in self.modalities:
            video_path = f"{self.root}/UESTC-MMEA-CL/rgb/{self.samples[index][0]}"        
            video_dict = dict(
                frame_dir=video_path,
                total_frames=self.samples[index][1],
                label=-1,
                start_index=1,
                filename_tmpl='frame_{:010}.jpg',
                modality='RGB')
            video_data = self.visual_pipeline(video_dict)

            output['visual'] = video_data['imgs'].squeeze(0)

        if 'inertial' in self.modalities:
            imu_path = f"{self.root}/UESTC-MMEA-CL/accelerator_MonoSelfPAB/{self.samples[index][0]}.npy"        
            imu = np.load(imu_path)
            imu = torch.Tensor(imu)
            imu = (imu - self._imu_mean) / self._imu_std
            
            p = 50 - len(imu)
            if p > 0:
                m = torch.nn.ZeroPad2d((0, 0, 0, p))
                imu = m(imu)
            elif p < 0:
                imu = imu[:50, :]

            output['inertial'] = imu
       
        output['target'] = self.targets[index]
        output['task_id'] = self.task_id[index]
        
        if self.past_logits is not None:
            output['past_logits'] = self.past_logits[index]

        return output

    def resample(self, index):
        self.samples = [self.samples[i] for i in index]
        self.targets = self.targets[index]  
        self.task_id = self.task_id[index]
        
        if self.past_logits is not None:
            self.past_logits = self.past_logits[index]

    def join(self, dataset):
        assert isinstance(dataset, type(self))
        
        if self.past_logits is not None or dataset.past_logits is not None:
            if self.past_logits is None:
                dim = dataset.past_logits.shape[1]
                self.past_logits = np.empty((len(self.samples),dim))
                self.past_logits.fill(np.nan)
            elif dataset.past_logits is None:
                dim = self.past_logits.shape[1]
                dataset.past_logits = np.empty((len(dataset.samples),dim))
                dataset.past_logits.fill(np.nan)
            
            self.past_logits = np.concatenate([self.past_logits, dataset.past_logits]).astype(np.float32)            
        
        self.samples = self.samples + dataset.samples
        self.targets = np.concatenate([self.targets, dataset.targets])
        
        self.task_id = np.concatenate([self.task_id, dataset.task_id])


class SAMSEMO(Dataset):
    TYPE = 'DIL'
    DOMAIN_ORDER = [
        ['EN', 'DE', 'ES', 'PL', 'KO'],
        ['DE', 'EN', 'ES', 'KO', 'PL'],
        ['ES', 'PL', 'KO', 'DE', 'EN'],
    ]    
    N_CLASSES = 5
    N_TASKS = 5
    N_CLASSES_PER_TASK = 5
    
    def __init__(self, args, task_id, modalities, train=True, augment=False):
        
        self.args = args
        self.root = args["data_path"]
        self.interval = 9
        self.augment = augment
        self.modalities = modalities
        
        domain = self.DOMAIN_ORDER[task_id[0]][task_id[1]]
        self.split = 'train' if train else 'test'
        
        samples = pickle.load(open(f"{self.root}/pkl/samsemo_{domain.lower()}_article.pkl", 'rb'))[self.split] 
        self.targets = np.array(samples['labels']).astype(float)
        
        self.meta = pickle.load(open(f"{self.root}/meta.pkl", 'rb'))    
        with open(f"{self.root}/splits/{self.split}_split_{domain.upper()}.txt", 'r') as f:
            samples = f.readlines()
        
        self.samples = []
        for sample in samples:
            self.samples.append((domain, sample[:-1], len(glob.glob(f"{self.root}/face/{domain.upper()}/{sample[:-1]}/*.jpg"))))                

        from transformers import BertTokenizer, SeamlessM4TFeatureExtractor
        self.text_tokenizer = BertTokenizer.from_pretrained("bert-base-multilingual-cased")        
        self.audio_processor = SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
        self.image_transform = transforms.ToTensor()
        
        self.sampling_rate = 16000
        
        self.task_id = np.ones(len(self.targets), dtype=int) * task_id[1]

        self.past_logits = None
        
    def __len__(self):
        return len(self.targets)        
        
    def __getitem__(self, index):
        domain, sample_id, n_frames = self.samples[index]

        output = {}
    
        if 'visual' in self.modalities:
            sample_rate = max(1, n_frames // 16)
            if self.split == 'train':
                start_ind = np.random.randint(0, max(1, n_frames - (16 * sample_rate) + 1))        
            else:
                start_ind = 0
            video = []
            for i in range(start_ind, n_frames, sample_rate):
                image = Image.open(f"{self.root}/face/{domain.upper()}/{sample_id}/image_{i}.jpg")
                video.append(self.image_transform(image))
                if len(video) == 16:
                    break

            mask = torch.ones(16, 14, 14, dtype=torch.float32)
            video = torch.stack(video, dim=0) # [T,C,H,W]
            video = video.permute(1, 0, 2, 3)  # [C,T,H,W]
            if len(video[0]) < 16:    
                # pad frames to 16
                mask[len(video[0]):] = 0
                video = F.pad(video, pad=[0, 0, 0, 0, 0, 16-len(video[0])], mode="replicate")
            output['visual'] = {'faces': video, 'mask': mask[::2].flatten().bool()}                

        if 'audio' in self.modalities:
            audio, sampling_rate = sf.read(f"{self.root}/raw/{domain.upper()}/{sample_id}/audio.wav")
            audio = audio.T
            audio = librosa.to_mono(audio)
            if self.sampling_rate and self.sampling_rate != sampling_rate:
                audio = librosa.resample(audio, orig_sr=sampling_rate, target_sr=self.sampling_rate)    
            audio = self.audio_processor(audio, sampling_rate=self.sampling_rate, 
                                         return_tensors="pt", max_length=512, padding='max_length', truncation=True)
            output['audio'] = {key: value.squeeze(0) for key, value in audio.items()}

        if 'text' in self.modalities:
            text = self.text_tokenizer(self.meta[sample_id]['text'], 
                                  return_tensors="pt", max_length=50, padding='max_length', truncation=True)
            output['text'] = {key: value.squeeze(0) for key, value in text.items()}
                    
        output['target'] = self.targets[index]
        output['task_id'] = self.task_id[index]
        
        if self.past_logits is not None:
            output['past_logits'] = self.past_logits[index]
            
        return output
    
    def resample(self, index):
        self.samples = [self.samples[i] for i in index]
        self.targets = self.targets[index]  
        self.task_id = self.task_id[index]
        
        if self.past_logits is not None:
            self.past_logits = self.past_logits[index]

    def join(self, dataset):
        assert isinstance(dataset, type(self))
        
        if self.past_logits is not None or dataset.past_logits is not None:
            if self.past_logits is None:
                dim = dataset.past_logits.shape[1]
                self.past_logits = np.empty((len(self.samples),dim))
                self.past_logits.fill(np.nan)
            elif dataset.past_logits is None:
                dim = self.past_logits.shape[1]
                dataset.past_logits = np.empty((len(dataset.samples),dim))
                dataset.past_logits.fill(np.nan)
            
            self.past_logits = np.concatenate([self.past_logits, dataset.past_logits]).astype(np.float32)            
        
        self.samples = self.samples + dataset.samples
        self.targets = np.concatenate([self.targets, dataset.targets])
        self.task_id = np.concatenate([self.task_id, dataset.task_id])
