from tagger.features import ast_tokens


def test_ast_tokens():
    tokens = ast_tokens(
        "import heapq\nfor i in range(3):\n    for j in range(3):\n        heapq.heappush(h, i % 2)"
    ).split()
    assert {"For>For", "CALL_heappush", "IMP_heapq", "MOD_OP"} <= set(tokens)


def test_ast_tokens_unparsable():
    assert ast_tokens("print 'x' +") == ""
