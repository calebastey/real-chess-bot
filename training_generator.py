import copy
import csv
import chess.pgn

pgn = open("data/rating_bands/rating_band_1200.pgn", "r")

with open('data/training_sets/training_set_1200.txt', 'w') as outfile:
    csvwriter = csv.writer(outfile)
    game = chess.pgn.read_game(pgn)
    while game:
        print(". ", end="")
        board = game.board()
        full_moveset = ['0000' for _ in range(200)]
        i = 0
        for move in game.mainline_moves():
            if i >= 200:
                continue
            this_move = move.uci()
            csv_moveset = copy.deepcopy(full_moveset)
            csv_moveset.append(this_move)

            full_moveset[i] = this_move
            i += 1

            csvwriter.writerow(csv_moveset)

        game = chess.pgn.read_game(pgn)

    
