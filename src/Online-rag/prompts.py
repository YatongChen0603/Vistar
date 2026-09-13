"""
Prompts used by Vistar, copied from the scripts that produced the paper's data.

1. VIDEO_PROMPTS: Qwen2.5-VL turns each training video into a one-sentence description,
   which is the text side of the IMU-video-text alignment and the retrieval database.
2. build_rag_prompt(): Qwen3 turns the retrieved candidates plus the IMU graph context
   into the final description of an IMU query.
"""

VIDEO_PROMPTS = {
    # head-mounted camera, no activity label available
    "Ego4d": (
        "You are given a corresponding first-person (egocentric) video, captured from a camera mounted on the head.\n"
        "Describe the situation of the head and body according to the height and orientation of the camera in only one sentence.\n"
        "For example:\n"
        "Inferred body actions (e.g., walking and watching phone, turning, standing, sitting and watching TV, bending down and brushing)"
    ),
    # multi-view, no activity label available
    "Egoexo4d": (
        "The input video includes four exo-vision cameras and three ego-vision cameras.\n"
        "Describe the fine-grained action as time series in the given video in one sentence. Do not describe any visual information.\n"
        "For example:\n"
        "The person is walking, then stops to pick up an object, and finally exits."
    ),
    # activity label available, given to the model as {label}
    "MM2021": (
        "You are given a video including the activity: {label}.\n"
        "Describe the fine-grained action as time series in the given video in one sentence. Do not describe any visual information.\n"
        "For example:\n"
        "The person is walking, then stops to pick up an object, and finally exits."
    ),
    # smart-glasses camera, activity label given as {label}
    "UESTC": (
        "You are an expert analyzing first-person (egocentric) video captured from smart glasses worn on a person's head.\n"
        "\n"
        "[Reference Action Context: '{label}']\n"
        "Use this context to understand the activity.\n"
        "\n"
        "IMPORTANT PRIOR: \n"
        "Because the camera is mounted on glasses, the CAMERA'S MOTION perfectly represents the person's HEAD MOTION. \n"
        "Your task is to describe the physical movement of the person's HEAD (inferred from camera panning, tilting, or bouncing) and any visible hand/body interactions.\n"
        "\n"
        "Rules:\n"
        "1. STRICTLY output ONLY ONE single sentence.\n"
        "2. Focus heavily on head kinematics (e.g., \"The person's head tilts downward\", \"The head rhythmically bounces\", \"The head remains mostly still\").\n"
        "3. Describe the main visible interaction (e.g., \"while their hands type on a keyboard\", \"as they walk up the stairs\").\n"
        "4. Do NOT use the words \"The camera\", \"The lens\", or \"The view\". Always attribute the motion to \"The person's head\" or \"The person\".\n"
        "\n"
        "Good Examples:\n"
        "- The person's head exhibits rhythmic vertical bouncing and slight side-to-side swaying as they walk up the stairs.\n"
        "- The person's head remains mostly still, tilted slightly downward, while their hands actively wash a dish in the sink.\n"
        "- The person's head tilts upwards smoothly as they raise a cup to their mouth to drink.\n"
        "- The person's head pans rapidly from left to right as they look around the room.\n"
        "\n"
        "Now, strictly following the rules, output ONE single sentence describing the head motion and physical interaction in this video:"
    ),
}

RAG_INSTRUCTION = (
    "Summarize the action in one sentence based on these IMU signal descriptions "
    "with cosine similarity. Don't output the thinking process. Only output the final answer.\n"
)


def build_rag_prompt(cand_texts, cand_sims, graph=None):
    """
    User message for Qwen3 (chat template applied with enable_thinking=False).

    cand_texts, cand_sims: top-K retrieved descriptions and their IMU-text cosine similarities
    graph: the query's entry of imu_graph.json (center_node, neighbors), or None for the flat prompt
    """
    knowledge = "".join(
        f"{i + 1}. {text} The similarity is {sim}.\n"
        for i, (text, sim) in enumerate(zip(cand_texts, cand_sims))
    )
    if graph is not None:
        knowledge += f"Use text {graph['center_node']} as the center text.\n"
        knowledge += ("The query signal is similiar with these signals, "
                      f"the corresponding text ids are: {graph['neighbors']}.\n")
    return RAG_INSTRUCTION + knowledge
