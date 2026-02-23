import re
def extract_and_parse(langchain_output):
    raw_content = langchain_output['messages'][-1].content
    clean_content = raw_content.strip()
    pattern = r"```(?:json)?\n?(.*?)\n?```"
    match = re.search(pattern, clean_content, re.DOTALL)
    if match:
        clean_content = match.group(1)
    try:
        return json.loads(clean_content)
    except json.JSONDecodeError:
        print(f"JSON error: {clean_content}")
        return {}

def record_history(round,history):
    state_for_history = {
        "Z_t_shape": list(current_state['Z_t'].shape) if current_state['Z_t'] is not None else None,
        "E_t": current_state['E_t'],
        'E_l':current_state['E_l'],
        "F_t": float(current_state['F_t']) if current_state['F_t'] is not None else None,
        "library_t": current_state['library_t'],
        "last_alpha": current_state['last_alpha'],
        'last_threshold':current_state['last_threshold'],
        "score_100":current_state.get('score_100'), 
        "score_1000":current_state.get('score_1000'),
    }
        
    history.append({
        "round": round,
        "state_after": state_for_history
    })
    return history