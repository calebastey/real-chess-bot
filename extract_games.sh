awk -v max_games=1000000 '
/^\[Event / {
  gameCount++
  if (gameCount > max_games) exit
}
{ print }
' big.pgn > first_100k_games.pgn