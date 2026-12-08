def extract_retrieved_contexts(response: dict, *, graph_rag: bool) -> list[str]:
    if graph_rag or "retrieved_contexts" in response:
        contexts = response.get("retrieved_contexts")
        if not isinstance(contexts, list) or not all(isinstance(part, str) and part.strip() for part in contexts):
            raise ValueError("Target response must include retrieved_contexts as a list of non-empty strings")
        return contexts

    sources = response.get("sources")
    if not isinstance(sources, list):
        raise ValueError("Open WebUI did not return sources with retrieval text")
    contexts = []
    for source in sources:
        documents = source.get("document") if isinstance(source, dict) else None
        if not isinstance(documents, list) or not documents:
            raise ValueError("Open WebUI source is missing its document chunks")
        if not all(isinstance(chunk, str) and chunk.strip() for chunk in documents):
            raise ValueError("Open WebUI returned an invalid source chunk")
        contexts.extend(documents)
    return contexts
