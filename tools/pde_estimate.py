import os
import numpy as np
import matplotlib.pyplot as plt
import base64
import importlib
import ast


import json
import requests
def get_send_request(temperature=0.75):
    URL = f"URL"
    API_KEY = "API_KEY"
    HEADERS = {
        'Accept': 'application/json',
        'Authorization': f'Bearer {API_KEY}',
        'User-Agent': 'Apifox/1.0.0 (https://apifox.com)',
        'Content-Type': 'application/json'
    }
        
    def _send_request(messages):
        count = 0
        while True and count < 10:
            count += 1
            payload = json.dumps({
                "model": 'gpt-4o',
                "messages": messages,
                "temperature": temperature,
                "max_tokens": 1024
            })
            session = requests.Session()
            session.keep_alive = False
            response = session.post(URL, headers=HEADERS, data=payload, verify=False)
            try:
                content = response.json()['choices'][0]['message']['content']
                break
            except:
                content = ""
                if count < 10:
                    print(f"Retry {count} times")
                else:
                    print("Failed to get response after 10 retries.")
                pass
        return content

    return _send_request
_send_request = get_send_request(temperature=0.75)

def _get_system_data_and_images(system):

    if system == 'lo':
        trajectory = np.load('data/PDE/lo.npy')
        qualitative_idx = [10, 25, 40, 55, 70, 85, 100, 115, 130, 145]
    elif system == 'fhn':
        trajectory = np.load('data/PDE/fhn.npy')
        qualitative_idx = [1, 100, 200, 300, 400, 500, 600, 700, 800, 900]
    elif system == 'bruss':
        trajectory = np.load('data/PDE/bruss.npy')
        qualitative_idx = [350, 375, 400, 425, 450, 475, 500, 525, 550, 575]
    elif system == 'sh':
        trajectory = np.load('data/PDE/sh.npy')
        qualitative_idx = [10, 30, 50, 70, 90, 110, 130, 150, 170, 190]
    elif system == 'ac':
        trajectory = np.load('data/PDE/ac.npy')
        qualitative_idx = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]
    elif system == 'gm':
        trajectory = np.load('data/PDE/gm.npy')
        qualitative_idx = [0, 50, 100, 150, 200, 250, 300, 350, 400, 450]
    else:
        raise ValueError(f"Unknown system: {system}")

    snapshots = trajectory[qualitative_idx]

    dir_path = os.path.join(os.path.dirname(__file__) if '__file__' in locals() else '.', 'tmp')
    os.makedirs(dir_path, exist_ok=True)

    image_data = []
    for i, snapshot in enumerate(snapshots):
        image = snapshot[0] if snapshot.ndim == 3 else snapshot
        plt.figure(figsize=(4, 4))
        plt.imshow(image, cmap='viridis')
        plt.title(f"Time: {i*5}")
        plt.axis('off')
        image_path = os.path.join(dir_path, f'snapshot_{i}.jpg')
        plt.savefig(image_path, bbox_inches='tight', dpi=150)
        plt.close()
        
        with open(image_path, "rb") as img_file:
            image_base64 = base64.b64encode(img_file.read()).decode('utf-8')
            image_data.append(image_base64)
    
    return image_data

def pde_estimate_operators(system):
    print(system)
    image_data = _get_system_data_and_images(system)
    messages = []
    user_text_message = """
    Below are snapshots of a two-dimensional spacetime system at different times, illustrating the system's evolution.
    This system is described by a partial differential equation. Based on the spacetime evolution pattern depicted in the image sequence, infer the possible terms contained in this partial differential equation.
    Common partial differential equation terms include:
    1. Regular terms: u, u^2, u^3, v, etc.
    2. Spatial derivative terms: Laplace's derivative, biharmonic derivative, etc.
    Please infer all possible terms and return them to me as a list, in the following format: ['u', 'u**2', 'u**3', 'v', 'laplacian', 'biharmonic'].
    Do not include any explanatory text; simply return the list.
    """
    user_content = [{"type": "text", "text": user_text_message}]
    for image_base64 in image_data:
        user_content.append({
            "type": "image_url",
            "image_url": { "url": f"data:image/jpeg;base64,{image_base64}", "detail": "high" }
        })
    messages.append({"role": "user", "content": user_content})
    content = _send_request(messages) 

    content = ast.literal_eval(content)
    return content


def pde_refine_operators_with_score(system, previous_operators,score, history=None):
    image_data = _get_system_data_and_images(system)
    prompt = f"""
    You are an expert in physics and mathematics, and your task is to identify the constituent terms of a partial differential equation (PDE) based on a series of images.
    Below is a sequence of images illustrating the evolution of the system.
    In a previous attempt, we used the following set of terms: {previous_operators}.
    This set of terms was evaluated using symbolic regression, resulting in a score: {score}.
    Note: A higher score indicates a better fit of the terms to the data. Our goal is to find combinations of terms that yield higher scores.

    """
    if history:
        prompt += "For reference, here is a history of past attempts：\n"
        for item in history:
            op_list=item['operators_estimate']
            old_score=item['score']
            prompt += f"- items: {op_list}, score: {old_score}\n"
    
    prompt += """
    A low score (representing a poor fit) strongly suggests that the previous itemset was incomplete. This could be because we missed some complex nonlinear terms, **or more importantly, the system might be described by a coupled partial differential equation system with two variables (u, v).** Based on this idea, reanalyze the graph and propose a new set of terms that are more likely to improve the score.
    You can add, delete, or modify terms in the previous list. If you suspect a bivariate system, boldly introduce terms containing `v`.
    Common partial differential equation terms include:
    1. Regular terms (univariate): u, u**2, u**3
    2. Regular terms (bivariate): v, v**2, u*v
    3. Spatial derivative terms: biharmonic, laplacian
    Please infer all possible terms and organize them into a list to return to me, in the following format: ['u', 'v', 'u*v', 'laplacian'].
    Do not include any explanatory text, just return the list.
    """
    user_content = [{"type": "text", "text": prompt}]
    for image_base64 in image_data:
        user_content.append({
            "type": "image_url",
            "image_url": { "url": f"data:image/jpeg;base64,{image_base64}" }
        })
    messages = [{"role": "user", "content": user_content}]

    content_str = _send_request(messages)
   
    try:
        content_list = ast.literal_eval(content_str)
    except (ValueError, SyntaxError):
        print("Error: Could not parse the returned string into a list. Returning empty list.")
        return []
    return content_list