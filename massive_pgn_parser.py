import chess.pgn

pgn = open("data/raw/first_1m_games.pgn", "r")

bands = list(range(0, 4000, 100))
files = {}
for band in bands:
    files[str(band)] = open(f'data/rating_bands/rating_band_{str(band)}.pgn', 'w')

game = chess.pgn.read_game(pgn)
i = 0
while game:
    if i % 500 == 0:
        print(f'{i}/1000000')
    game = chess.pgn.read_game(pgn)
    white_elo = int(game.headers['WhiteElo'])
    black_elo = int(game.headers['BlackElo'])
    event = game.headers['Event']
    if event == 'Rated Rapid game':
        elo_band = int((white_elo + black_elo) / 2 / 100) * 100
        print(game, file=files[str(elo_band)], end="\n\n")

    game = chess.pgn.read_game(pgn)
    i += 1