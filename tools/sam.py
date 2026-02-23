import numpy as np
import cv2
import torch
import os
import natsort
import itertools
import random
from torchvision.ops import box_iou
import json
from tqdm import tqdm

from tools.segment_anything import SamAutomaticMaskGenerator, sam_model_registry




def read_image(image_path):
    image = cv2.imread(image_path)  
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  
    return image


def init_model(size):
    print(torch.cuda.is_available()) 
    path = {
        'b': "tools/segment_anything/weights/sam_vit_b_01ec64.pth",
        'h': "tools/segment_anything/weights/sam_vit_h_4b8939.pth",
        'l': "tools/segment_anything/weights/sam_vit_l_0b3195.pth",
    }
    sam = sam_model_registry[f"vit_{size}"](checkpoint=path[size]).to("cuda")
    mask_generator = SamAutomaticMaskGenerator(sam)
    return mask_generator


def main(image_folder, sam_size, save_path, system=None, save_image=False, save_json=True, use_postprocess=True):
    mask_generator = init_model(sam_size)
    index = 0
    bbox_dict = {}
    
    for image_path in image_folder:
        raw_image = read_image(image_path)
        masks = mask_generator.generate(raw_image)
        best_mask = []
        for i in masks:
            if i["area"] < 250 and i["area"] > 150:
                best_mask.append(i)

        bbox4track = change_mask_to_bbox(best_mask)
        bbox_dict[index] = bbox4track
        print(f"Processed {index} images")
        index += 1
    
    if use_postprocess:
        bbox_dict = filter_no_need_bbox(bbox_dict)
    
    if save_image:
        index = 0
        for image_path in image_folder:
            raw_image = read_image(image_path)
            best_mask = bbox_dict[index]
            save_bbox_image(raw_image, best_mask, save_path, index, system)
            index += 1
    
    bbox_lst = []
    for i in range(len(bbox_dict)):
        bbox_lst.append(bbox_dict[i])
    
    if save_json:
        output_file = os.path.join(save_path, f"output_det_res.json")
        os.makedirs(save_path, exist_ok=True)
        with open(output_file, 'w', encoding="utf-8") as file:
            json.dump(bbox_lst, file, indent=4)

    return bbox_lst


def change_mask_to_bbox(best_mask):
    bbox = []
    for i in range(len(best_mask)):
        x_min, y_min, width, height = best_mask[i]['bbox']
        x_max, y_max = x_min + width, y_min + height
        bbox.append([x_min, y_min, x_max, y_max, best_mask[i]['stability_score']])
    return bbox


def save_bbox_image(raw_image, best_mask, save_path, index, system):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    for i in range(len(best_mask)):
        x_min, y_min, x_max, y_max = best_mask[i][:4]
        x_min, y_min, x_max, y_max = map(int, [x_min, y_min, x_max, y_max])
        cv2.rectangle(raw_image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)  
    cv2.imwrite(os.path.join(save_path, f"{index}.jpg"), cv2.cvtColor(raw_image, cv2.COLOR_RGB2BGR))


def read_image_folder(image_folder):
    image_list = []
    for root, dirs, files in os.walk(image_folder):
        for file in files:
            if os.path.splitext(file)[1] in ['.jpg', '.png', '.jpeg']:
                image_list.append(os.path.join(root, file))
    image_list = natsort.natsorted(image_list)
    return image_list


def filter_no_need_bbox(bbox_dict: dict):
    dict_len = len(bbox_dict)
    count_dict = {}  # {5: 115, 6: 83, 4: 2}
    for i in range(dict_len):
        item = len(bbox_dict[i])
        count_dict[item] = count_dict.get(item, 0) + 1
    max_bbox_num = max(count_dict, key=lambda k: k if (count_dict[k] > dict_len // 10 and count_dict[k] > 5) else float('-inf'))
    sample_lst = []
    for i in range(dict_len):
        if len(bbox_dict[i]) == max_bbox_num:
            sample_lst.append(i)
    sample_keys = sorted(random.sample(sample_lst, 5)) 
    combine_keys = list(itertools.combinations(sample_keys, 2))
    bbox_to_move = []
    for key in range(len(combine_keys)):
        frame1 = bbox_dict[combine_keys[key][0]]  
        frame2 = bbox_dict[combine_keys[key][1]]
        for i in range(len(frame1)):
            bbox1 = torch.tensor(frame1[i][:4]).unsqueeze(0)
            for j in range(len(frame2)):
                bbox2 = torch.tensor(frame2[j][:4]).unsqueeze(0)
                if box_iou(bbox1, bbox2) > 0.9:
                    flag = True
                    for k in range(len(bbox_to_move)):
                        if box_iou(bbox1, bbox_to_move[k]) > 0.9:
                            flag = False
                            break
                    if flag:
                        bbox_to_move.append(bbox1)
    for i in range(dict_len):
        frame = bbox_dict[i]
        to_del = []
        for j in range(len(frame)):
            bbox = frame[j][:4]
            for k in range(len(bbox_to_move)):
                if box_iou(torch.tensor(bbox).unsqueeze(0), bbox_to_move[k]) > 0.9:
                    to_del.append(frame[j])
                    break
        for j in range(len(to_del)):
            frame.remove(to_del[j])
        bbox_dict[i] = frame
    return bbox_dict




def detect_obj_trajectory(system, sam_size='b'):
    # Read images
    image_folder = f"data/figures/{system}/origin"
    image_list = read_image_folder(image_folder)
    
    # Load SAM model
    mask_generator = init_model(sam_size)
    bbox_dict = {}
    
    # Detect objects in each image
    pbar = tqdm(enumerate(image_list), total=len(image_list))
    for i, image_path in pbar:
        pbar.set_description(f"Processing image {i+1}/{len(image_list)}")
        raw_image = read_image(image_path)
        masks = mask_generator.generate(raw_image)
        best_mask = []
        for mask in masks:
            if mask["area"] < 250 and mask["area"] > 150:
                best_mask.append(mask)

        bbox4track = change_mask_to_bbox(best_mask)
        bbox_dict[i] = bbox4track
    
    # Post-process to filter out unnecessary bounding boxes
    bbox_dict = filter_no_need_bbox(bbox_dict)
    
    # Convert bbox_dict to a list for easier handling
    coord_lst = []
    for i in range(len(image_list)):
        if i not in bbox_dict or len(bbox_dict[i]) == 0:
            coord_x, coord_y = 0, 0
        else:
            bbox = bbox_dict[i][0]
            coord_x, coord_y = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        coord_lst.append([coord_x, coord_y])

    return np.array(coord_lst)




if __name__ == '__main__':
    system = "linear"
    image_folder = f"data/figures/{system}/origin"
    image_list = read_image_folder(image_folder)
    save_path = f"./sam_output/{system}"
    main(image_list, sam_size='b', save_path=save_path, system=system, save_image=True, save_json=True, use_postprocess=True)
