"""Task templates and source positions for the text tower. Never interpolate user text twice."""
from typing import Literal, get_args


TASK = Literal["none", "search_query", "document", "question_answering", "fact_checking",
               "code_retrieval", "classification", "clustering", "sentence_similarity"]
NAMED_SPAN = Literal["prefix", "title", "body"]
TASKS = get_args(TASK)
NAMES = get_args(NAMED_SPAN)

# The Qwen search instruction matches the model card's Transformers example.
# The other English instructions are local defaults, customizable via raw input.
QWEN_INSTRUCTIONS = {
    "search_query": "Given a web search query, retrieve relevant passages that answer the query",
    "question_answering": "Given a question, retrieve passages that answer the question",
    "fact_checking": "Given a claim, retrieve evidence that supports or refutes the claim",
    "code_retrieval": "Given a programming query, retrieve relevant code snippets",
    "classification": "Represent this text for classification by topic",
    "clustering": "Represent this text for clustering by topic",
    "sentence_similarity": "Represent this sentence for semantic similarity",
}

# A template is a header ending immediately before the body. A titled document
# uses a pair of delimiters instead so repeated text or literal braces are safe.
HEADERS = {
    "embeddinggemma2": {
        "none": "", "document": "title: none | text: ",
        **{task: f"task: {name} | query: " for task, name in {
            "search_query": "search result", "question_answering": "question answering",
            "fact_checking": "fact checking", "code_retrieval": "code retrieval",
            "classification": "classification", "clustering": "clustering",
            "sentence_similarity": "sentence similarity",
        }.items()},
    },
    "qwen3": {
        "none": "", "document": "",
        **{task: f"Instruct: {instruction}\nQuery:" for task, instruction in QWEN_INSTRUCTIONS.items()},
    },
    "e5": {**dict.fromkeys(TASKS, "query: "), "none": "", "document": "passage: "},
    "minilm": dict.fromkeys(TASKS, ""),
    "text-embedding-3-small": dict.fromkeys(TASKS, ""),
    "text-embedding-3-large": dict.fromkeys(TASKS, ""),
}
TITLE_DELIMITERS = {"embeddinggemma2": ("title: ", " | text: "), "e5": ("passage: ", "\n"),
                    "qwen3": ("", "\n"), "minilm": ("", "\n"),
                    "text-embedding-3-small": ("", "\n"), "text-embedding-3-large": ("", "\n")}

# Qwen supports 32..1024; OpenAI v3 supports arbitrary leading MRL dimensions up to full width.
MRL_DIMS = {"embeddinggemma2": [768, 512, 256, 128], "qwen3": [1024, 768, 512, 256, 128, 64, 32],
            "e5": [], "minilm": [],
            "text-embedding-3-small": [1536, 1024, 512, 256],
            "text-embedding-3-large": [3072, 1536, 1024, 512, 256]}


def format_text(model, text, task="none", title=None):
    """Return the actual UTF-8 input and Unicode boundaries, before tokenization."""
    header = HEADERS[model][task]
    title_chars = None
    if task == "document" and title:
        before, after = TITLE_DELIMITERS[model]
        header = before + title + after
        title_chars = [len(before), len(before) + len(title)]
    return header + text, {"body_start": len(header), "title": title_chars}


def task_capabilities(model):
    return {
        "task_presets": {task: format_text(model, "{text}", task)[0] for task in TASKS},
        "document_with_title": format_text(model, "{text}", "document", "{title}")[0],
        "title_style": "model_template" if model == "embeddinggemma2" else "local_first_line",
        "local_instructions": [task for task in QWEN_INSTRUCTIONS if task != "search_query"]
                              if model == "qwen3" else [],
        "named_spans": list(NAMES),
        "recommended_mrl_dims": MRL_DIMS[model],
        "mrl_supported": bool(MRL_DIMS[model]),
    }
