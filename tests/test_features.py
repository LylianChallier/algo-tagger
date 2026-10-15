from tagger.features import ast_tokens, constraint_tokens


def test_constraint_scientific_notation():
    spec = "$$$1 \\le n \\le 2 \\cdot 10^5$$$"
    assert "BOUND_n_1e5" in constraint_tokens(spec).split()


def test_constraint_subscript_and_braces():
    tokens = constraint_tokens("$$$1 \\le a_i \\le 10^{12}$$$").split()
    assert "BOUND_a_1e12" in tokens and "MAXBOUND_1e12" in tokens


def test_constraint_plain_number_and_symbolic_bound():
    tokens = constraint_tokens(
        "$$$1 \\le t \\le 1000$$$ $$$1 \\le u_i \\le n$$$"
    ).split()
    assert "BOUND_t_1e3" in tokens and "BOUND_u_n" in tokens


def test_limits():
    assert constraint_tokens("", "2 seconds", "256 megabytes").split() == [
        "TIME_2",
        "MEM_256",
    ]


def test_ast_tokens():
    tokens = ast_tokens(
        "import heapq\nfor i in range(3):\n    for j in range(3):\n        heapq.heappush(h, i % 2)"
    ).split()
    assert {"For>For", "CALL_heappush", "IMP_heapq", "MOD_OP"} <= set(tokens)


def test_ast_tokens_unparsable():
    assert ast_tokens("print 'x' +") == ""
