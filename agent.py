import os
import sklearn
from typing import Optional
import cv2
import base64
import numpy as np
import json
from pathlib import Path
from utils import extract_and_parse
from tools.tools_list import classify_physics_problem_by_video,extract_obj_trajectory_sam,extract_field_trajectory_vae,detect_outliers_with_llm,smooth_and_refine_trajectory
from tools.tools_list import discover_governing_equation,select_library_with_llm,collect_operators_with_llm,collect_operators_with_llm_score,discover_pde,planner_llm_judge,plot_results,save_experiment_report
from prompt import PLANNER_AGENT_SYSTEM_PROMPT,VARIABLE_AGENT_SYSTEM_PROMPT,EQUATION_AGENT_SYSTEM_PROMPT,EXPERIMENT_AGENT_SYSTEM_PROMPT
global  system

variable_agent_tools = [
    classify_physics_problem_by_video,
    extract_obj_trajectory_sam,
    extract_field_trajectory_vae,
    detect_outliers_with_llm,
    smooth_and_refine_trajectory,

]

equation_agent_tools = [
   discover_pde,
   select_library_with_llm,
   collect_operators_with_llm,
   collect_operators_with_llm_score,
   discover_governing_equation,
]

planner_agent_tools=[planner_llm_judge]

experiment_agent_tools=[save_experiment_report, plot_results]

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain.chat_models import init_chat_model
from typing import Any
from langgraph.store.memory import InMemoryStore
from langchain.tools import tool, ToolRuntime
from dataclasses import dataclass

@dataclass
class UserContext:
    system: str
    round : int

llm = ChatOpenAI(model="gpt-4o-mini",temperature=0,max_tokens=None,
    timeout=None,
    max_retries=2,
    api_key="api_key",  
    base_url="base_url",
    )
llm_4o = ChatOpenAI(model="gpt-4o",max_tokens=None,
    timeout=None,
    max_retries=2,
    api_key="api_key",  
    base_url="base_url",
    )

store = InMemoryStore()
history = []
library_history=[]
library_content=[]
operators_history=[]
current_state = {"Z_t": None, "E_t": None,"E_l": None, "F_t": None,'library_t':None,"library_history":library_history,"library_content":library_content,'pred_trajectory':None,
                 'current_plot_file_path':None,'operators_history':operators_history,'operators_result':None,"sr_round":None,"last_alpha":None,'last_threshold':None,"problem_type":None, "image":None, "score_100":None, "score_1000":None}

store.put(
    ("global",),  
    "current_state",   
    current_state 
)

variable_agent = create_agent(
    model=llm,
    context_schema=UserContext,
    tools=variable_agent_tools,
    system_prompt=VARIABLE_AGENT_SYSTEM_PROMPT,
    store=store
)

equation_agent = create_agent(
    model=llm,
    tools=equation_agent_tools,
    context_schema=UserContext,
    system_prompt=EQUATION_AGENT_SYSTEM_PROMPT,
    store=store
)
experiment_agent = create_agent(
    model=llm,
    tools=experiment_agent_tools,
    context_schema=UserContext,
    system_prompt=EXPERIMENT_AGENT_SYSTEM_PROMPT,
    store=store
)
planner_agent = create_agent(
    model=llm_4o,
    context_schema=UserContext,
    tools=planner_agent_tools,
    system_prompt=PLANNER_SYSTEM_PROMPT,
    store=store,
)

def main_loop(system,THRESHOLD): 
    problem_type = None 
    MAX_ROUNDS = 15
    refine="False"
    agent_to_call=None
    history = []
    planner_decision=[]
    for t in range(MAX_ROUNDS):
        if t == 0:
            # --- [ step 1: Variable Agent ] ---
            messages={"messages": [
        {"role": "user", "content": f"Please begin processing the system ：'{system}' (round {t})."}]} 
            agent_result = variable_agent.invoke(messages,store=store,context=UserContext(system=system,round=t))
            # --- [ step 2: Equation Agent] ---
            problem_type=store.get(("global",), "current_state").value['problem_type']
            operators_result=store.get(("global",), "current_state").value['operators_result']
            if operators_result:
                agent_input = {
                "messages": [
                    ("user", f"Analyze the state and execute one step. State: refine={refine}, problem_type={problem_type},operators_result={operators_result}")
                ],
                "system": system  }
            else:
                agent_input = {
                "messages": [
                    ("user", f"Analyze the state and execute one step. State: refine={refine}, problem_type={problem_type}")
                ],
                "system": system  }
            agent_result = equation_agent.invoke(agent_input,store=store, context=UserContext(system=system,round=t))
             # --- [ step 3: Experiment Agent] ---
            exp_input = {
                "messages": [("user", "Please compute metrics and plot results for the current equation.")]
            }
            experiment_agent.invoke(exp_input, store=store, context=UserContext(system=system, round=t))
            history=record_history(t,history)
            if store.get(("global",), "current_state").value['F_t'] >THRESHOLD:
                break
            current_state = store.get(("global",), "current_state").value
            E_t = current_state["E_t"]
            F_t = current_state["F_t"]
            problem_type = current_state['problem_type']
            operators_history=current_state['operators_history']
            # --- [ step 4: Planner Agent] ---
            plan_agent_input = f"Analyze the current state: E_t：{E_t}, F_t：{F_t}, problem_type：'{problem_type}', operators_history：'{operators_history},planner_decision:'{planner_decision}'"
            messages={"messages": [
        {"role": "user", "content": plan_agent_input}]}    
            agent_result = planner_agent.invoke(messages,store=store, context=UserContext(system=system,round=t))
            agent_result = extract_and_parse(agent_result)
            agent_to_call=agent_result['agent_to_call']
            planner_decision.append(agent_to_call)

        else:
            if agent_to_call=='VariableAgent':
                refine='False'
                messages={"messages": [
                {"role": "user", "content": f"Please begin processing the system: '{system}' (round {t})."}]} 
                agent_result = variable_agent.invoke(messages,store=store,context=UserContext(system=system,round=t))
            if agent_to_call=='EquationAgent':
                refine='True'
            problem_type=store.get(("global",), "current_state").value['problem_type']
            operators_result=store.get(("global",), "current_state").value['operators_result']
            if operators_result:
                agent_input = {
                "messages": [
                    ("user", f"Analyze the state and execute one step. State: refine={refine}, problem_type={problem_type},operators_result={operators_result}")
                ],
                "system": system  }
            else:
                agent_input = {
                "messages": [
                    ("user", f"Analyze the state and execute one step. State: refine={refine}, problem_type={problem_type}")
                ],
                "system": system  }
            agent_result = equation_agent.invoke(agent_input,store=store, context=UserContext(system=system,round=t))
            exp_input = {
                    "messages": [("user", "Please compute metrics and plot results for the current equation.")]
            }
            experiment_agent.invoke(exp_input, store=store, context=UserContext(system=system, round=t))
            history=record_history(t,history)
            if store.get(("global",), "current_state").value['F_t'] >THRESHOLD:
                break
            current_state = store.get(("global",), "current_state").value
            E_t = current_state["E_t"]
            F_t = current_state["F_t"]
            problem_type = current_state['problem_type']
            operators_history=current_state['operators_history']

            plan_agent_input = f"Analyze the current state: E_t={E_t}, F_t={F_t}, problem_type='{problem_type}', operators_history='{operators_history}'"
            messages={"messages": [{"role": "user", "content": plan_agent_input}]}    
            agent_result = planner_agent.invoke(messages,store=store, context=UserContext(system=system,round=t))
            agent_result = extract_and_parse(agent_result)
            agent_to_call=agent_result['agent_to_call']
            planner_decision.append(agent_to_call)
    
    candidate_results = [
        item for item in history 
        if item['state_after'].get('E_t') is not None
    ]
    
    if not candidate_results:
        return

    if problem_type == 'field' or problem_type == 'trajectory':
        valid_candidates = [
            r for r in candidate_results 
            if r['state_after'].get('E_l') is not None and r['state_after']['E_l'][0] < 10 and r['state_after']['E_l'][1] < 10
        ]
        if not valid_candidates:
            valid_candidates = candidate_results
        
        if not valid_candidates: 
            return

        best_round = max(valid_candidates , key=lambda x: x['state_after'].get('F_t') or -1)
        print(f"best score round {best_round['round']}:")
        print(f" equation: {best_round['state_after']['E_t']}")
        print(f" score: {best_round['state_after'].get('F_t', 0):.4f}")
        print(f" length: {best_round['state_after'].get('E_l')}")
        print(f" R_2@100_score: {best_round['state_after'].get('score_100', 0):.4f}")
        print(f" R_2@1000_score: {best_round['state_after'].get('score_1000', 0):.4f}")
    else:
        best_round = max(candidate_results, key=lambda x: x['state_after'].get('F_t') or -1)
        print(f"best score round {best_round['round']}:")
        print(f" equation: {best_round['state_after']['E_t']}")
        print(f" score: {best_round['state_after'].get('F_t', 0):.4f}")



if __name__ == '__main__':
    system='BZ'
    THRESHOLD=0.98
    main_loop(system,THRESHOLD)