# parsing labels, segment and crop raw videos.
import argparse
import os
import sys

sys.path.append(os.getcwd())


def crop_face(root: str):
    from util.face_sdk.face_crop import process_images
    source_dir = "/home/evelyn/continual_multimodal/data/samsemo/raw"
    target_dir = "/home/evelyn/continual_multimodal/data/samsemo/face"
#     process_videos(source_dir, target_dir, ext="mp4")    
    process_images(source_dir, target_dir)



parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", help="Root directory of CelebV-HQ")
args = parser.parse_args()

if __name__ == '__main__':
    data_root = args.data_dir
    crop_face(data_root)
