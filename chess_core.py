"""
code commun pour le notebook et play.py. Encodage, réseau, recherche, game
"""

import math
from collections import Counter

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu"), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"


# --------------------------------------------------------------
# coups <-> index 
# - le nn choisit un coup parmi une liste fixe
# - Les positions sont toujours vues du coté du joueur au trait (échéquier retourné pour les noirs), donc on utilise que les coups des blancs

QUEEN_DIRECTIONS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
KNIGHT_JUMPS = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]

def on_board(file, rank):
    return 0 <= file < 8 and 0 <= rank < 8

def _move_table():
    """
    Liste tous les coups possibles (1880) sont :
        - soit un déplacement de dame (vertical, horizontal, diag d'une distance quelconque)
        - soit saut de cavalier
    ça prend bien en compte tous les déplacements possibles (tour, fou, roi, pions et roque)
    + ajout des promotions (4 coups par pion)
    """
    moves = []
    for sq in chess.SQUARES:
        file, rank = chess.square_file(sq), chess.square_rank(sq)

        for df, dr in QUEEN_DIRECTIONS: # 1-7 cases dans chaque direction
            for k in range(1, 8):
                if not on_board(file + df * k, rank + dr * k):
                    break
                moves.append(chess.Move(sq, chess.square(file + df * k, rank + dr * k)))

        for df, dr in KNIGHT_JUMPS:
            if on_board(file + df, rank + dr):
                moves.append(chess.Move(sq, chess.square(file + df, rank + dr)))

    for file in range(8): # pion de 7e rangée qui avance ou prend
        for df in (-1, 0, 1):
            if on_board(file + df, 7):
                for piece in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
                    moves.append(chess.Move(chess.square(file, 6), chess.square(file + df, 7), piece))

    return moves

MOVES = _move_table()                             # index -> coup
MOVE_INDEX = {m: i for i, m in enumerate(MOVES)}  # coup -> idx


def _flip(m):
    return chess.Move(chess.square_mirror(m.from_square), chess.square_mirror(m.to_square), m.promotion)

def encode_move(move, turn):
    return MOVE_INDEX[move if turn == chess.WHITE else _flip(move)]

def decode_move(index, turn):
    return MOVES[index] if turn == chess.WHITE else _flip(MOVES[index])

def legal_mask(board):
    mask = np.zeros(len(MOVES), dtype=bool)
    mask[[encode_move(m, board.turn) for m in board.legal_moves]] = True
    return mask


# --------------------------------------------------------------
# Positions

def board_to_compact(board):
    """
    Position = 67 octets.
        0-63 : contenu de chaque case :
            0=vide, 
            1-6=joueur (pions, cavalier, fou, tour, dame, roi), 
            7-12=adversaire (idem) (et l'échiquier est retourné quand les noirs jouent)
        64 : droits de roque, 4 bits (petit et grand pour les deux joueurs)
        65 : colonne où une prise en passant est possible (1-8), 0 sinon
        66 : nb de demi-coups depuis la dernière prise ou poussée de pion (règle 50 coups)
        """
    x = np.zeros(67, dtype=np.uint8)
    player = board.turn
    for square, piece in board.piece_map().items():
        if player == chess.BLACK:
            square = chess.square_mirror(square)
        x[square] = piece.piece_type + (0 if piece.color == player else 6)
    x[64] = (board.has_kingside_castling_rights(player) + 2 * board.has_queenside_castling_rights(player)
             + 4 * board.has_kingside_castling_rights(not player) + 8 * board.has_queenside_castling_rights(not player))
    if board.ep_square is not None and board.has_legal_en_passant():
        x[65] = chess.square_file(board.ep_square) + 1
    x[66] = min(board.halfmove_clock, 100)
    return x

def compact_to_planes(x):
    """
    67 octets -> 18 images 8x8, le format d'entrée du réseau ([N, 67] -> [N, 18, 8, 8]).
        0-11 : une image one-hot par type de pièce (6 pour le joueur, 6 pour l'adversaire) 1 dans une case qui contient la pièce, 0 sinon
        12-15 : droits de roque (image pleine de 1 si autorisé, 0 sinon)
        16 : case de prise en passant (image de 0, sauf parfois un 1 dans la 6e rangée quand c'est possible)
        17 : compteur des 50 tours, ramené à [0, 1] (remis à 0 après une prise, 1 après 100 demi-coups)
        """
    x = torch.as_tensor(np.asarray(x)).long().reshape(-1, 67)
    planes = torch.zeros(len(x), 18, 64)

    # one-hot: le code de chaque case (entre 0 et 12 (case vide + 6 pièces joueur + 6 pièces adversaire)) 
    # on enlève le premier plan (cases vides)
    planes[:, :12] = F.one_hot(x[:, :64], 13)[..., 1:].permute(0, 2, 1).float()

    # droits de roque
    for i in range(4):
        planes[:, 12 + i] = ((x[:, 64] >> i) & 1).float()[:, None]  # i-ème droit de roque

    # prise en passant
    ep = torch.nonzero(x[:, 65]).squeeze(1)
    planes[ep, 16, 40 + x[ep, 65] - 1] = 1

    # compteur des 50 tours
    planes[:, 17] = x[:, 66, None] / 100

    return planes.view(-1, 18, 8, 8)


# --------------------------------------------------------------
# Réseau 
class ResidualBlock(nn.Module):
    """Bloc résiduel : 2 convolutions 3x3 + batchnorm + ReLU"""
    def __init__(self, c):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        self.c2, self.b2 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)

    def forward(self, x):
        return F.relu(x + self.b2(self.c2(F.relu(self.b1(self.c1(x))))))

class ChessNetwork(nn.Module):
    """Réseau NN qui lit la position puis deux têtes :
        - body : 
        - policy : score pour chacun des coups
        - value : 3 scores (gain/nulle/perte) pour le joueur au trait
        """
    def __init__(self, blocks=10, channels=128):
        super().__init__()
        self.blocks, self.channels = blocks, channels

        # début de chaque tête : réduit à 32 images, puis aplatit en un vecteur de 32 × 64 = 2048 valeurs
        head = lambda: [nn.Conv2d(channels, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(), nn.Flatten()]
        self.body = nn.Sequential(
                nn.Conv2d(18, channels, 3, padding=1, bias=False), 
                nn.BatchNorm2d(channels), 
                nn.ReLU(), 
                *[ResidualBlock(channels) for _ in range(blocks)]
            )
        self.policy = nn.Sequential(
                *head(), 
                nn.Linear(32 * 64, len(MOVES))
            )
        self.value = nn.Sequential(
                *head(), 
                nn.Linear(32 * 64, 128), 
                nn.ReLU(), 
                nn.Linear(128, 3)
            )

    def forward(self, x):
        x = self.body(x)
        return self.policy(x), self.value(x)

def save_model(model, path):
    torch.save({"blocks": model.blocks, "channels": model.channels, "state_dict": model.state_dict()}, path)


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu")
    model = ChessNetwork(ckpt["blocks"], ckpt["channels"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


# --------------------------------------------------------------
# Vision / Recherche
# (calcul de quelques coups en avance)

# scores en centipions
VALUES = {chess.PAWN: 100, chess.KNIGHT: 300, chess.BISHOP: 300, chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
MATE = 100_000

def material(board):
    """Avance matérielle du joueur au trait"""
    return sum(VALUES[p.piece_type] * (1 if p.color == board.turn else -1) for p in board.piece_map().values())


def endgame_bonus(board):
    """
    Guide le bot vers un mat quand il a un avantage matériel important mais qu'il ne voit pas encore le mat.
    avec 4 pions d'avance ou plus : 
        - repousser et enfermer le roi adverse, 
        - approcher son roi
    Sinon, toutes les positions "dame vs roi" se valent et il peut pas prendre de décision claire
    """
    balance = sum(VALUES[p.piece_type] * (1 if p.color else -1) for p in board.piece_map().values())
    if abs(balance) < 400:
        return 0
    strong = chess.WHITE if balance > 0 else chess.BLACK

    k, K = board.king(not strong), board.king(strong) # roi du camp faible, roi du camp fort
    f, r = chess.square_file(k), chess.square_rank(k)
    edge = max(3 - f, f - 4) + max(3 - r, r - 4) # 0 au centre, 6 dans un coin
    free = sum(not board.is_attacked_by(strong, sq) and board.color_at(sq) != (not strong)
               for sq in chess.SquareSet(chess.BB_KING_ATTACKS[k]))  # cases ou il peut encore aller
    bonus = 10 * edge + 6 * (7 - chess.square_distance(k, K)) + 8 * (8 - free)

    return bonus if board.turn == strong else -bonus


class Bot:
    """
    Classe qui represente le joueur -> reçoit une position et choisit un coup (combine le NN et la recherche) :
        - réseau : évalue la position et propose les coups prometteurs
        - recherche : explore quelques coups (depth) en avance pour choisir le meilleur
        - au bout du calcul, juge la position : matériel + avis du NN + endgame_bonus
        => joue le coup qui mène à la meilleure position, même si l'adversaire joue au mieux
    (si depth=0, il joue juste le coup préféré du NN)

    Méthodes : 
        - network : avis du NN sur la position (coups légaux triés avec leur proba, score en centipions)
        - terminal : score si la partie est finie à cette position (mat ou nulle), sinon None
        - candidates : choisit les coups qui valent la peine d'être calculés (top_k coups du NN + toutes les prises et tous les échecs)
        - negamax: meilleur score atteignable en `depth` demi-coups, si les deux camps jouent au mieux (alpha-beta: on saute les coups qui sont déjà prouvés moins bons)
        - quiescence : fin de calcul => on continue seulement les prises (4 au plus), pour ne pas s'arrêter au milieu d'un échange (ex: compter une dame prise sans voir qu'elle est reprise ensuite)
        - choose : calcule chaque coup et chosiit le meilleur
    """

    def __init__(self, model, device, depth=3, top_k=6):
        self.model, self.device, self.depth, self.top_k = model, device, depth, top_k
        self.cache = {}         # position -> réponse du réseau (une mm position revient souvent)
        self.path = Counter()   # positions du calcul en cours (pour les répétitions)

    @torch.no_grad()
    def network(self, board):
        key = board._transposition_key()
        if key not in self.cache:
            if len(self.cache) > 300_000:
                self.cache.clear()
            policy, value = self.model(compact_to_planes(board_to_compact(board)).to(self.device))
            # policy: garde que les coups légaux et transforme les scores en proba
            logits = policy[0].float().cpu().numpy()
            mask = legal_mask(board)
            probs = np.exp(np.where(mask, logits, -np.inf) - logits[mask].max())
            probs /= probs.sum()
            idx = np.flatnonzero(mask)
            idx = idx[np.argsort(-probs[idx])]
            # value : chances de gain/nulle -> score attendu (s = [0,1]) -> centipions, limités à +-2 pions
            win, draw, _ = torch.softmax(value[0].float(), 0).tolist()
            s = min(max(win + draw / 2, 1e-3), 1 - 1e-3)
            self.cache[key] = ([(decode_move(i, board.turn), probs[i]) for i in idx],
                               max(-200, min(200, 200 * math.log10(s / (1 - s)))))
        return self.cache[key]

    def terminal(self, board, ply):
        if board.is_checkmate():
            return -MATE + ply  # le joueur au trait se fait mat en ply demi-coups
        if board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock >= 100:
            return 0
        if ply > 0 and (self.path[board._transposition_key()] or board.is_repetition(3)):
            return 0
        return None

    def candidates(self, board):
        moves = [m for m, _ in self.network(board)[0]]
        if board.is_check():
            return moves
        
        return moves[:self.top_k] + [m for m in moves[self.top_k:] if board.is_capture(m) or board.gives_check(m)]

    def negamax(self, board, depth, alpha, beta, ply, value):
        end = self.terminal(board, ply)
        if end is not None:
            return end
        if depth <= 0:
            return self.quiescence(board, alpha, beta, ply, value, 4)
        value = self.network(board)[1]  # avis du réseau
        key = board._transposition_key()
        self.path[key] += 1
        best = -MATE

        for move in self.candidates(board):
            board.push(move)
            forced = board.is_check() and board.legal_moves.count() <= 2  # suite forcée = on prolonge
            score = -self.negamax(board, depth - 1 + (forced and ply < self.depth + 4), -beta, -alpha, ply + 1, -value)
            board.pop()
            best, alpha = max(best, score), max(alpha, score)
            if alpha >= beta:
                break  # l'adversaire doit éviter cette ligne donc on l'ignore
        self.path[key] -= 1
        return best

    def quiescence(self, board, alpha, beta, ply, value, qdepth):
        end = self.terminal(board, ply)
        if end is not None:
            return end
        stand = material(board) + value + endgame_bonus(board)  # score si on s'arrête là
        if stand >= beta or qdepth == 0:
            return stand
        alpha = max(alpha, stand)
        for move in [m for m in board.legal_moves if board.is_capture(m) or m.promotion]:
            board.push(move)
            score = -self.quiescence(board, -beta, -alpha, ply + 1, -value, qdepth - 1)
            board.pop()
            stand, alpha = max(stand, score), max(alpha, score)
            if alpha >= beta:
                break
        return stand

    def choose(self, board):
        moves, value = self.network(board)
        if self.depth == 0:
            return moves[0][0], [(m, p, None) for m, p in moves]
        
        probs, options = dict(moves), []
        self.path = Counter({board._transposition_key(): 1})
        for move in self.candidates(board):
            board.push(move)
            forced = board.is_check() and board.legal_moves.count() <= 2
            score = -self.negamax(board, self.depth - 1 + forced, -MATE, MATE, 1, -value)
            static = -(material(board) + endgame_bonus(board))  # départage si score égal
            board.pop()
            options.append((score, static, probs[move], move))
        
        options.sort(key=lambda o: o[:3], reverse=True) # tri : score > pos immédiate > preférence NN

        return options[0][3], [(m, p, s) for s, _, p, m in options]


def describe(score):
    if score is None:
        return ""
    if abs(score) > MATE - 1000:
        n = (MATE - abs(score) + 1) // 2
        return f"mat en {n}" if score > 0 else f"mat contre lui en {n}"
    return f"{score / 100:+.1f}"


# --------------------------------------------------------------
# partie 

REASONS = {chess.Termination.CHECKMATE: "mat", 
           chess.Termination.STALEMATE: "pat", 
           chess.Termination.INSUFFICIENT_MATERIAL: "matériel insuffisant", 
           chess.Termination.FIVEFOLD_REPETITION: "5 répétitions", 
           chess.Termination.SEVENTYFIVE_MOVES: "75 coups"}

def game_over(board):
    if board.is_checkmate():
        return board.result(), "mat"
    if board.is_repetition(3):
        return "1/2-1/2", "triple répétition"
    if board.halfmove_clock >= 100:
        return "1/2-1/2", "règle des 50 coups"
    outcome = board.outcome()
    return (outcome.result(), REASONS[outcome.termination]) if outcome else None

def play(bot, human=chess.WHITE, show_board=False, show_top=True):
    """Pour jouer dans la console :
        - coups en notation algébrique (e4, Nf3, O-O) ou UCI (e2e4)
        - cmd : board, undo, quit
        """
    
    board, white = chess.Board(), ""
    print(" N° | Blancs   | Noirs")

    while not game_over(board):
        n = board.fullmove_number
        if board.turn != human:
            move, options = bot.choose(board)
            if show_top:
                print("     options du bot : " + " | ".join(
                    f"{board.san(m)} {p:.0%} {describe(s)}".strip() for m, p, s in options[:5]))
            san = board.san(move)
            board.push(move)
            if board.turn == chess.WHITE:
                print(f"{n:3d} | {white:8} | {san}")
            white = san
            continue

        if show_board:
            print(board.unicode(orientation=human, empty_square="·"))
        text = input(f"{n:3d} | {white:8} | " if human == chess.BLACK else "Votre coup : ").strip()

        if text == "quit":
            return board
        
        if text == "board":
            print(board.unicode(orientation=human, empty_square="·"))
            continue

        if text == "undo" and len(board.move_stack) >= 2:
            board.pop(), board.pop()
            if board.move_stack:
                last = board.pop()
                white = board.san(last)
                board.push(last)
            continue

        try:
            move = board.parse_san(text)
        except ValueError:
            try:
                move = board.parse_uci(text)
            except ValueError:
                print("Coup invalide.")
                continue
        white = board.san(move)
        board.push(move)
    result, reason = game_over(board)
    print(f"\nRésultat : {result} ({reason})\n{chess.Board().variation_san(board.move_stack)}")
    return board


