"""Jouer contre le modèle save

    ex: 
    python play.py
    python play.py --black --board
    python play.py --depth 0 --no-top
"""

import argparse
import chess
from chess_core import Bot, get_device, load_model, play

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="models/model.pt")
parser.add_argument("--black", action="store_true", help="jouer les noirs")
parser.add_argument("--depth", type=int, default=3, help="coups calculés à l'avance (0 = pas de recherche en profondeur)")
parser.add_argument("--board", action="store_true", help="afficher l'échiquier avant chaque coup (pas beau dans la console franchement)")
parser.add_argument("--no-top", action="store_true", help="ne pas afficher les 5 meilleurs coups du bot")
args = parser.parse_args()


device = get_device()
bot = Bot(load_model(args.model, device), device, depth=args.depth)
play(bot, chess.BLACK if args.black else chess.WHITE, show_board=args.board, show_top=not args.no_top)