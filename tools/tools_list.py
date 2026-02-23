from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage,SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolArg, tool
from langchain.tools import tool, ToolRuntime
from typing_extensions import Annotated
import os
from typing import Optional
import cv2
import base64
import numpy as np
import json
from pathlib import Path
import glob 
from tools.sam import detect_obj_trajectory
from tools.sindy import symbolic_regression
from tools.transform import pixel_to_ground_truth
from tools.smooth import smooth_trajectory, correct_specified_points
from tools.vae import detect_field_trajectory
from tools.pde_operators import collect_operators
from tools.pde_sindy import discover_pde_from_features
from tools.pde_estimate import pde_estimate_operators,pde_refine_operators_with_score
from tools.utils_function import encode_image_to_base64
from dataclasses import dataclass


class OutlierDetectionResponse(BaseModel):
    outlier_indices: list[int] = Field(description="A Python list containing the indices of all data points identified as outliers. If there are no outliers, it should be an empty list.")

class ClassificationResponse(BaseModel):
    problem_type: str = Field(description="The classification result of the problem type that the physics image belongs to. It must be one of these three strings: 'trajectory', 'field', or 'pde'.")

class LibrarySelectionResponse(BaseModel):
    reasoning: str = Field(description="A step-by-step reasoning process detailing how the function libraries are selected based on the image features.")
    library_config: str = Field(description="The final selected function library configuration string, for example, 'poly-1, sin, cos'.")


@tool
def classify_physics_problem_by_video(system_name: str, runtime: ToolRuntime) -> str:
    """
    Classifies the physics problem based on the video.
    You MUST provide the 'current_state' string, which contains the summary of all previous steps.
    """
    current_state = runtime.store.get(("global",), "current_state").value

    if system_name in ['lo','fhn','bruss','sh','ac','gm']:
        frames_dir_path = f"/path/{system_name}"
    else:
        frames_dir_path = f"/path/{system_name}/origin"
    if system == 'LO':
        trajectory = np.load('data/PDE/lo.npy')
        qualitative_idx = [10, 25, 40, 55, 70, 85, 100, 115, 130, 145]
    elif system == 'FHN':
        trajectory = np.load('data/PDE/fhn.npy')
        qualitative_idx = [1, 100, 200, 300, 400, 500, 600, 700, 800, 900]
    elif system == 'Bruss':
        trajectory = np.load('data/PDE/bruss.npy')
        qualitative_idx = [350, 375, 400, 425, 450, 475, 500, 525, 550, 575]
    elif system == 'SH':
        trajectory = np.load('data/PDE/sh.npy')
        qualitative_idx = [10, 30, 50, 70, 90, 110, 130, 150, 170, 190]
    elif system == 'AC':
        trajectory = np.load('data/PDE/ac.npy')
        qualitative_idx = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]
    elif system == 'GM':
        trajectory = np.load('data/PDE/gm.npy')
        qualitative_idx = [0, 50, 100, 150, 200, 250, 300, 350, 400, 450]
    else:
        raise ValueError(f"Unknown system: {system}")
    try:
        all_filenames = os.listdir(frames_dir_path)
        file_paths = [f for f in all_filenames if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        file_paths.sort()

        file_paths = [os.path.join(frames_dir_path, f) for f in file_paths]
        total_frames = len(file_paths)
        if total_frames < 3:
            return 'trajectory'
        frame_indices = [int(total_frames * 0.1), int(total_frames * 0.2), int(total_frames * 0.3),int(total_frames * 0.4),int(total_frames * 0.5)]
        
        base64_images = []
        for idx in frame_indices:
            image_path = file_paths[idx]
            frame = cv2.imread(image_path)
            if frame is None:
                continue
            _, buffer = cv2.imencode('.jpg', frame)
            base64_image = base64.b64encode(buffer).decode('utf-8')
            base64_images.append(base64_image)
        
        if not base64_images:
            return 'trajectory'

    except Exception as e:
        return 'trajectory'

    llm = ChatOpenAI(
        model="gpt-4omini",
        api_key="api_key",  
        base_url="base_url", 
        max_tokens=1024
    )
    parser = JsonOutputParser(pydantic_object=ClassificationResponse)

    prompt_text = f"""
You are a top physicist and visual analysis AI. Your task is to observe the provided multiple images from the same
scene and determine whether this scene records ”Motion Trajectory”, ”Physical Field”, or ”Partial Differential Equation
(PDE)”.
Visual Definitions of Three Problem Types:
    1. Motion Trajectory (trajectory): The background is a forest (or similar), and there is a white dot in the center
    whose position changes over time, moving from one location to another.
    2. Physical Field (field): There is no obvious change in the position of an object. It is mainly continuous, smoothly
    changing patterns, textures, or color changes, such as weather maps or fluid velocity fields. It typically does not
    contain discrete, clear-edged objects or hotspots.
    3. Partial Differential Equation (pde): The image typically shows the distribution of a physical quantity in a 2D
    space (grid). It looks like a heatmap, particle concentration map, or wave propagation. Characterized by a relatively
    uniform background scattered with multiple discrete areas (”hotspots”) of varying intensity or color, which may evolve
    in shape, brightness, and position over time, but are usually not simple displacements of a single object.
Your Task: Carefully observe these images and determine the type of scene they collectively constitute.
Output Format Requirements: You must output strictly in the following JSON format, without adding any extra explanation or description.
{format instructions}
Please analyze the above images and return your judgment result
"""
    
    message_content = [{"type": "text", "text": prompt_text}]
    for b64_img in base64_images:
        message_content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{b64_img}"
            }
        })

    try:
        human_message = HumanMessage(content=message_content)
        response_message = llm.invoke([human_message])
        response = parser.parse(response_message.content)
        classification = response['problem_type']
        if classification not in ['trajectory', 'field', 'pde']:
            return 'trajectory'
        return classification  
    except Exception as e:
        return 'trajectory'
    return "field"



@tool
def planner_llm_judge( runtime: ToolRuntime):
    '''
    '''
    system = runtime.context.system
    round = runtime.context.round
    current_state = runtime.store.get(("global",), "current_state").value
    image_path = current_state['current_plot_file_path']
    try: 
        frame = cv2.imread(image_path)
        _, buffer = cv2.imencode('.jpg', frame)
        base64_image = encode_image_to_base64(image_path)
    except Exception as e:
        pass
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        api_key="api_key",  
        base_url="base_url",
        max_tokens=1024,
        temperature=0.0 
    )

    prompt_text = '''
You are a professional AI Physics Analyst. Your task is to analyze the current state of a 'field' type task and decide
whether the next step should be data optimization, equation optimization, or termination.
You MUST analyze the incoming fitting plot ('Detected' Blue Curve vs. 'SINDY Predicted' Orange Curve).
Your decision process must be strictly divided into two stages and executed sequentially:
Stage 1: Evaluate Data Quality (Look ONLY at the 'Detected' Blue Curve)
• Judgment: Does the blue curve exhibit any of the following ”bad data” features?
    1. High-frequency noise/chaos: The trajectory is messy, full of high-frequency noise, has sharp angles, or physi-
    cally meaningless jitters.
    2. Topological errors: The trajectory has self-intersecting loops (e.g., '8' shape) or overlaps that break uniqueness.
    3. Overly complex structure (Key Judgment): The trajectory looks smooth but is structurally abnormally
    complex. For example, it shows multi-layered, tightly wound inner or outer spirals whose complexity far
    exceeds simple orbits, causing SINDy (orange curve) to fit a completely unrelated simple shape.
    4. Trajectory too simple: e.g., a straight line, indicating failure to discover low-dimensional physical quantities.
• Decision:
    - If any feature (1, 2, 3, or 4) exists: Conclude that data quality is the current bottleneck (data is poorly
    represented in the current observation space). MUST prioritize data optimization. Return {"next step":
    "refine variable"}.
    - If data quality is good: (Blue curve is relatively smooth without jitter, structure is clear and physical features are
    distinguishable, e.g., simple limit cycles, single-layer spirals, or decaying curves) → Proceed to Stage 2.
Stage 2: Evaluate Fitting (Blue vs. Orange) (If data quality is good)
• Judgment 2.1 (Underfitting): The orange curve ('SINDY Predicted') is obviously too simple or very short, failing to capture the full dynamics of the blue curve.
    - Decision: {"next step": "refine equation"}
• Judgment 2.2 (Overfitting): Score F t is high but the Equation E t is extremely complex, or the orange curve fluctuates violently, trying to fit the minor noise of the blue curve.
    - Decision: {"next step": "refine equation"}
Stage 3: Final Optimization (High Score F t > 0.98 Phase)
• Judgment: Is F t > 0.98, and the macro shapes of both curves are highly consistent (e.g., both are spirals), but the blue curve has more ”burrs” or ”jitters” than the orange curve?
• Decision:
    - If Yes: {"next step": "refine variable"} (Enter data purification phase).
    - If No: {"next step": "refine equation"}.
Output Format: Your response must be a single JSON object with the format {"next step": "ACTION"}, where ACTION must be one of refine variable, refine equation.

'''
    planner_message_content = [
        {
            "type": "text",
            "text": f'''These are images of my object's motion and the fitted trajectory. Please help me analyze them.'''
        }
    ]
    if base64_image:
        planner_message_content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{base64_image}"
                }
            }
        )
    messages_to_send = [
          SystemMessage(content=prompt_text),       
          HumanMessage(content=planner_message_content)   
      ]  
    response = llm.invoke(messages_to_send)                                    
    return response
        



@tool
def extract_obj_trajectory_sam(runtime: ToolRuntime,sam_size="h"):
    """
    """
    current_state = runtime.store.get(("global",), "current_state").value
    system = runtime.context.system
    coords = detect_obj_trajectory(system, sam_size)
    current_state['Z_t']=coords
    runtime.store.put(("global",), "current_state",current_state)

    return True


@tool
def select_library_with_llm(image_path: str, runtime: ToolRuntime) -> str:
    """
    Invokes a multimodal LLM to analyze the trajectory image and selects the optimal library_config based on preset logic.
    Args:
        image_path (str): The complete path to the trajectory fitting image to be analyzed.
        history (List[Dict]): A list of past call history to avoid repeated failures.
    Returns:
        str: The library_config string selected by the LLM; returns 'poly-1' if failure occurs.
    """
    system = runtime.context.system
    round = runtime.context.round
    current_state = runtime.store.get(("global",), "current_state").value
    image_path = f"./output/{system}/sindy-{round-1}.png"
    store = runtime.store
    library_config=['poly-1','poly-2','poly-3','sin', 'cos','exp']
    library_history=current_state['library_history']
    library_content=current_state['library_content']
    try:
        if not os.path.exists(image_path):
            return {"selected_library":library_config,"library_content":library_content}
            
        frame = cv2.imread(image_path)
        if frame is None:
            return {"selected_library":library_config,"library_content":library_content}

        _, buffer = cv2.imencode('.jpg', frame)
        base64_image = encode_image_to_base64(image_path)
    except Exception as e:
        return {"selected_library":library_config,"library_content":library_content}
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        api_key="api_key",  
        base_url="base_url",
        max_tokens=1024,
        temperature=0.0 
    )
    parser = JsonOutputParser(pydantic_object=LibrarySelectionResponse)
    prompt_text = f'''
You are a top physicist and visual analysis AI. Your task is to observe the provided trajectory plot and select the most
suitable function library (library config) for this physical system.
Image Interpretation:
    • Blue Curve: This is the real trajectory data of the system, your main subject of analysis.
    • Orange Curve: This is the fitting result from the previous step. If it deviates significantly from the blue line, you can ignore it.
    • library config: You have the following libraries available: 'poly-1', 'poly-2', 'poly-3', 'sin', 'cos',
    'exp'. Try experimenting with different library config options; multiple libraries can be combined!
        ##### library config Toolbox: How to select the correct function library
If you have tried the same library multiple times and failed, try another one. For example, if poly-2 has been tried more than twice without success, try exp/sin/cos!
• 'poly-1' (Linear System - Basic Dynamics):
    - Description: This is the most basic and simple function library, representing linear dynamical systems. When in
    doubt, you should try this option first.
    - Visual Features: It is suitable for fitting all smooth, basic trajectories, such as: standard circular or elliptical closed
    orbits; regular, well-formed inward converging or outward diverging spirals.
    - Decision Guide: If the trajectory looks ”clean” and without complex twists or extra oscillations, start here.
• 'poly-2' (Nonlinear System - Complex Attractors):
    - Description: Introduces quadratic terms, capable of describing more complex nonlinear interactions.
    - Visual Features: Used when 'poly-1' fails to capture the asymmetry or more complex curvature of the trajectory. It can generate: chaotic attractors (e.g., the famous ”Lorenz butterfly” shape); asymmetric closed loops
    or limit cycles.
• 'poly-3' (High-order System - Sharp Turns):
    - Description: Introduces cubic terms, enabling it to fit trajectories with more drastic changes.
    - Visual Features: Used for fitting trajectories with sharp turns or atypical symmetries, such as: trajectories with
    right-angle bends or outward spreading square spirals.
• 'poly-2', 'sin', 'cos' (Periodic System - Oscillations and Waves):
    - Description: Adds trigonometric functions to the system base, specifically for describing periodic behavior.
    - Visual Features: If the trajectory shows obvious periodic ”wobbles”, ”ripples”, or ”jitters” on top of its
    overall motion (like a spiral or orbital motion), this is usually the correct choice.
• 'poly-1', 'exp' (Exponential System - Fast Convergence/Divergence):
    - Description: Adds exponential functions to the linear system base, used to describe extremely fast processes.
    - Visual Features: Used when the trajectory diverges or converges at an extremely high speed, e.g., the system
    starts from an initial point and, after a very fast transient process, quickly converges to a stable elliptical limit cycle orbit.
Output Format Requirements: You must output strictly in the following JSON format, without adding any extra explanation or description.
{parser.get_format_instructions()}
'''
    planner_message_content = [
        {
            "type": "text",
            "text": f'''This is an image of my object's motion trajectory. Please help me analyze which library_config can be used to fit this blue trajectory? What library_config combinations have I already tried?{str(library_history)},try other library_config.'''
        }
    ]
    print("planner_message_content",planner_message_content)
    if base64_image:
        planner_message_content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{base64_image}"
                }
            }
        )
    messages_to_send = [
          SystemMessage(content=prompt_text),      
          HumanMessage(content=planner_message_content)   
      ]  
    response = llm.invoke(messages_to_send) 
    decision_json = response.content
    json_start = decision_json.find('{')
    json_end = decision_json.rfind('}')
    if json_start != -1 and json_end != -1:
        decision_json = decision_json[json_start:json_end+1]
    else:
        decision_json = decision_json 
            
    decision = json.loads(decision_json)
    selected_library = decision['library_config']

    library_history=current_state['library_history']
    current_state['library_t'] = selected_library
    library_history.append(selected_library)
    current_state['sr_round']=0
    current_state['library_content'] = decision["reasoning"]
    runtime.store.put(("global",), "current_state",current_state)
    return {"selected_library":selected_library,"library_content":decision["reasoning"]}
        
  
    
@tool
def extract_field_trajectory_vae(runtime: ToolRuntime):
    """
    detect_field_trajectory
    """
    system = runtime.context.system
    round = runtime.context.round
    current_state = runtime.store.get(("global",), "current_state").value
    equations=current_state['E_t']
    path=f"/path/{system}/{round}.pth"
    coords = detect_field_trajectory(system=system, path=path,bottleneck=2, equations=equations) 
    current_state['Z_t']=coords
    runtime.store.put(("global",), "current_state",current_state)
    
    return True

@tool
def detect_outliers_with_llm(runtime: ToolRuntime,W=500, H=500) -> list[int]:
    """
    """
    system = runtime.context.system
    current_state = runtime.store.get(("global",), "current_state").value
    trajectory= current_state['Z_t']
    trajectory = np.array(trajectory)
    llm = ChatOpenAI(
        model="gpt-4o",
        api_key="api_key",  
        base_url="base_url", 
    )
    
    formatted_trajectory = ""
    for i, point in enumerate(trajectory):
        formatted_trajectory += f"{i}: ({point[0]:.2f}, {point[1]:.2f})\n"

    parser = JsonOutputParser(pydantic_object=OutlierDetectionResponse)
    prompt_template = """
    You are a professional physics data analysis expert. Your task is to analyze the provided 2D motion trajectory data and identify outliers.
    Outlier Definition: Your analysis should be based on physical principles, such as sudden changes in velocity or
    acceleration. Outliers refer to points that appear physically unreasonable, such as instantaneous jumps or sharp turns
    appearing in an otherwise smooth trajectory.
    Output Format Requirements: You must output strictly in the following JSON format, without adding any extra expla-
    nation or description.
    {format instructions}
    Trajectory Data:
    {trajectory data}
    Please analyze the above data and return the JSON result.
    """

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["trajectory_data"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    chain = prompt | llm | parser
    try:
        response = chain.invoke({"trajectory_data": formatted_trajectory})
        outlier_indices = response['outlier_indices']
    except Exception as e:
        return []
    coords = correct_specified_points(trajectory, specified_points=outlier_indices, mode='interp')
    coords = pixel_to_ground_truth(coords, system=system, W=W, H=H)
    file_path = f'./trajectory_coords_{system}.npy'
    np.save(file_path, coords)
    current_state['Z_t']=coords
    runtime.store.put(("global",), "current_state",current_state)
    return True

    


@tool
def smooth_and_refine_trajectory(runtime: ToolRuntime,trajectory: list, window_length=3, polyorder=1):
    """
    """
    current_state = runtime.store.get(("global",), "current_state").value
    trajectory=current_state['Z_t']
    trajectory = np.array(trajectory)
    smoothed_coords = smooth_trajectory(trajectory, mode='interp', window_length=window_length, polyorder=polyorder)
    current_state['Z_t']=smoothed_coords
    runtime.store.put(("global",), "current_state",current_state)
    return True

@tool
def discover_governing_equation(runtime: ToolRuntime,alpha_sr=0.05, threshold=0.05,library_config=["poly-1"]) -> dict:
    """

    """

    system = runtime.context.system
    round = runtime.context.round
    current_state = runtime.store.get(("global",), "current_state").value
    trajectory=current_state['Z_t']
    library_config_now = current_state['library_t']
    if library_config_now:
        library_config=library_config_now
    library_config_in=[] 
    library=["poly-1","poly-2","poly-3","sin","cos","exp"]
    for item in library:
        if item in library_config:
            library_config_in.append(item)
    score, length, equation, pred ,score_100, score_1000= symbolic_regression(system=system, X=trajectory, threshold=threshold, alpha=alpha_sr, lib_list=library_config_in)
    equations_=[]
    for equation_ in equation:
        equation_=equation_.replace('x0',"x")
        equation_=equation_.replace('x1',"y")
        equations_.append(equation_)
    current_state['E_t']=equations_
    if score_1000!=0:
        current_state['F_t']=score_1000
    else:
        current_state['F_t']=score
    current_state['E_l']=length
    current_state['alpha_used']=alpha_sr
    current_state['threshold_used']=threshold
    current_state['score_100']=score_100
    current_state['score_1000']=score_1000
    current_state['pred_trajectory'] = pred
    runtime.store.put(("global",), "current_state",current_state)

    return {"equation": equation, "score": score, "length": length, "alpha_used": alpha_sr, "threshold_used": threshold,"score_100":score_100,"score_1000":score_1000}

@tool
def collect_operators_with_llm(runtime: ToolRuntime):
    """

    """
    system = runtime.context.system
    current_state = runtime.store.get(("global",), "current_state").value
    operators_estimate=['u', 'u**2', 'laplacian']
    current_state['operators_result']=operators_estimate
    runtime.store.put(("global",), "current_state",current_state)

    return operators_estimate

@tool  
def collect_operators_with_llm_score(runtime: ToolRuntime):
    """
    
    """
    system = runtime.context.system
    current_state = runtime.store.get(("global",), "current_state").value
    operators_history=current_state['operators_history']
    previous_score=current_state['F_t']
    operators_estimate=operators_history[-1]['operators_estimate']
    operators_estimate=pde_refine_operators_with_score(system, previous_operators=operators_estimate, score=previous_score,history=operators_history)
    current_state['operators_result']=operators_estimate
    runtime.store.put(("global",), "current_state",current_state)

    return operators_estimate


@tool
def discover_pde(runtime: ToolRuntime):
    """

    """

    system = runtime.context.system
    current_state= runtime.store.get(("global",), "current_state").value
    operators_result=current_state['operators_result']
    values, names = collect_operators(system=system, operators=operators_result)
    result = discover_pde_from_features(
        system=system, 
        feature_values_list=values,
        feature_names_list=names,
        threshold=0.01,     
        alpha=0.01,
    )

    current_state['E_t'] = result['equations']
    current_state['F_t'] = result['score']
    current_state['operators_history'].append({'equations':result['equations'],'score':result['score'],"operators_estimate":operators_result})
    runtime.store.put(("global",), "current_state",current_state)
    
    return {'equations':result['equations'],'score':result['score'],"operators_estimate":operators_result}

def plot_results(runtime: ToolRuntime) -> dict:
    """
    
    """
    import matplotlib.pyplot as plt
    from pathlib import Path
    import numpy as np

    system = runtime.context.system
    round_num = runtime.context.round
    
    current_state = runtime.store.get(("global",), "current_state").value
    trajectory = current_state.get('Z_t')
    pred = current_state.get('pred_trajectory')
    if trajectory is None or pred is None:
        return {"error": "Missing trajectory data. Please run discover_governing_equation first."}
    plt.figure(figsize=(6, 6))
    if trajectory is not None:
        plt.plot(trajectory[:, 0], trajectory[:, 1], label='Detected', alpha=0.8)
    
    if pred is not None:
        if pred.shape[1] >= 2:
             plt.plot(pred[:, 0], pred[:, 1], label='SINDy Predicted', alpha=0.8)
    plt.axis('equal')
    plt.legend()
    
    file_path = Path(f"./output/{system}/sindy-{round_num}.png")
    directory = file_path.parent
    if not directory.exists():
        directory.mkdir(parents=True, exist_ok=True)

    plt.savefig(file_path, dpi=300)
    plt.close() 
    current_state['current_plot_file_path']=file_path
    runtime.store.put(("global",), "current_state",current_state)
    
    return {"status": "success", "image_path": str(file_path)}

def save_experiment_report(runtime: ToolRuntime):
    """
    """
    system = runtime.context.system
    round_num = runtime.context.round
    current_state = runtime.store.get(("global",), "current_state").value
    F_t = current_state.get('F_t', "N/A")         
    E_t = current_state.get('E_t', ["N/A"])       
    E_l = current_state.get('E_l', "N/A")         
    image_path = current_state['current_plot_file_path']
    if isinstance(E_t, list):
        equation_str = "\n".join([f"  - {eq}" for eq in E_t])
    else:
        equation_str = f"  - {E_t}"
    
    analyzer_llm = ChatOpenAI(
        model="gpt-4o", 
        temperature=0.1,
        api_key="api_key", 
        base_url="base_url"
    )
    analysis_result = "Analysis skipped."
    try:
        if image_path is not None:
            with open(image_path, "rb") as image_file:
                encoded_image = base64.b64encode(image_file.read()).decode('utf-8')
            prompt_text = f"""
            You are an expert physicist analyzing a scientific discovery report.
            
            [Context]
            - System Name: {system}
            - Discovered Equation: {equation_str}
            - R2 Score (F_t): {F_t} (Threshold is usually 0.98)
            
            [Task]
            Please look at the attached plot (Red is Predicted, Blue is Ground Truth) and the metrics above.
            Provide a brief, 3-bullet point analysis.
            
            Your analysis should cover:
            1. Visual fit: Does the trajectory look stable? Is it a limit cycle, attractor, or chaotic?
            2. Quantitative accuracy: What does the R2 score imply?
            3. Physics interpretation: Do the terms in the equation match the expected behavior?

            [Output Format Example]
            The trajectory exhibits a stable limit cycle matching the reference.
            Ft > 0.98 indicates high quantitative accuracy.
            Terms match the expected polynomial form.
            """
            
            messages = [
                HumanMessage(content=[
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded_image}"}}
                ])
            ]
            image_status_text = f"Image Path: {image_path}"

        else:
            prompt_text = f"""
            You are an expert physicist analyzing a scientific discovery report.
            
            [Context]
            - System Name: {system}
            - Discovered Equation: {equation_str}
            - R2 Score (F_t): {F_t} (Threshold is usually 0.98)
            - Image: NOT AVAILABLE (Blind analysis)
            
            [Task]
            Based ONLY on the metrics and the equation form, provide a brief, 3-bullet point analysis.
            
            Your analysis should cover:
            1. Quantitative accuracy: Is the R2 score ({F_t}) sufficient for this type of system?
            2. Equation Complexity: Is the equation length ({E_l}) parsimonious?
            3. Theoretical Plausibility: Do the terms (e.g., linear vs nonlinear) make sense for a system like '{system}'?

            [Output Format Example]
            Ft is high enough to suggest a valid model despite missing visualization.
            The equation structure suggests a non-linear oscillator.
            Terms appear consistent with standard physical laws.
            """
            
            messages = [HumanMessage(content=prompt_text)]
            image_status_text = "Image Path: N/A (Not generated or missing)"

        response = analyzer_llm.invoke(messages)
        analysis_result = response.content

    except Exception as e:
        analysis_result = f"Error generating analysis: {str(e)}"

    report_content = f"""
        ==================================================
                    EVALUATION REPORT
        ==================================================
        System Name   : {system}
        Current Round : {round_num}
        ==================================================

        [METRICS SUMMARY]
        -----------------
        R² Score (F_t)  : {F_t}
        Equation Length : {E_l}

        [DISCOVERY RESULTS]
        -------------------
        Governing Equation (E_t):
        {equation_str}

        [VISUALIZATION]
        ---------------
        Visual Summary Path: 
        {image_status_text}

        [ANALYSIS HINTS]
        ----------------
        {analysis_result}

        ==================================================
    """
    output_file_path = Path(f"./output/{system}/report-{round_num}.txt")
    

    directory = output_file_path.parent
    if not directory.exists():
        directory.mkdir(parents=True, exist_ok=True)

    try:
        with open(output_file_path, "w", encoding="utf-8") as f:
            f.write(report_content)
        return {"status": "success", "report_path": str(output_file_path)}
    except Exception as e:
        return {"status": "error", "message": str(e)}

