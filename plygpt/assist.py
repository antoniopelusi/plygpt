import chess

DEPTH = 3
MARGIN = 100
MATE = 100_000

VALUE = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}


def evaluate(board):
    """
    Compute the static material balance from the perspective of the side to move.

    Iterates over all pieces on the board, adding piece values for the active
    player and subtracting piece values for the opponent.
    """
    score = 0
    for piece in board.piece_map().values():
        value = VALUE[piece.piece_type]
        score += value if piece.color == board.turn else -value
    return score


def order_key(board, move):
    """
    Compute the MVV-LVA move ordering priority score for capturing moves.

    Assigns 0 to quiet moves and calculates attacker value minus 10x victim value,
    prioritizing high-value captures executed by lower-value pieces.
    """
    if not board.is_capture(move):
        return 0
    victim = board.piece_type_at(move.to_square) or chess.PAWN
    attacker = board.piece_type_at(move.from_square)
    return VALUE[attacker] - 10 * VALUE[victim]


def ordered(board, moves):
    """
    Sort moves using the MVV-LVA heuristic to optimize alpha-beta pruning.

    Applies standard sorting on candidate moves using order_key as the sorting key.
    """
    return sorted(moves, key=lambda move: order_key(board, move))


def captures(board):
    """
    Generate and return all legal capturing moves ordered by MVV-LVA priority.

    Filters legal moves for captures and sorts them using the move ordering heuristic.
    """
    return ordered(board, (m for m in board.legal_moves if board.is_capture(m)))


def quiesce(board, alpha, beta):
    """
    Search capture sequences to reach a tactically quiet evaluation at leaf nodes.

    Establishes a stand-pat baseline, explores tactical captures recursively within
    alpha-beta bounds, and prunes remaining branches upon a beta cutoff.
    """
    best = evaluate(board)
    if best >= beta:
        return best
    alpha = max(alpha, best)
    for move in captures(board):
        board.push(move)
        score = -quiesce(board, -beta, -alpha)
        board.pop()
        best = max(best, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            break
    return best


def negamax(board, depth, alpha, beta):
    """
    Evaluate chess positions using fixed-depth negamax search with alpha-beta pruning.

    Handles terminal mate/draw states, transitions to quiescence search at depth 0,
    and explores ordered legal moves with recursive score negation and pruning.
    """
    if board.is_checkmate():
        return -MATE - depth
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    if depth == 0:
        return quiesce(board, alpha, beta)
    best = -2 * MATE
    for move in ordered(board, board.legal_moves):
        board.push(move)
        score = -negamax(board, depth - 1, -beta, -alpha)
        board.pop()
        best = max(best, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            break
    return best


def safe_moves(board, moves):
    """
    Filter candidate moves to eliminate immediate blunders and material losses.

    Searches model-ordered moves using a window bounded below by best score minus margin,
    pruning refuted candidates early and returning moves within MARGIN of the best score.
    """
    scores = {}
    best = -2 * MATE
    for move in moves:
        board.push(move)
        scores[move] = -negamax(board, DEPTH - 1, -2 * MATE, MARGIN + 1 - best)
        board.pop()
        best = max(best, scores[move])
    return {m for m, s in scores.items() if s >= best - MARGIN}, best
