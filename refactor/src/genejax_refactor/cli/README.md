# cli

Owns command-line argument parsing.

Allowed responsibilities:

- parse arguments
- construct documented request records
- connect runtime and observers once implementation begins
- expose `genejax-refactor-run` as the production-alignment run entry point

Forbidden responsibilities:

- path resolution logic that belongs in `case`
- runtime algorithms
- output/profile/memory implementation details
- importing legacy `genejax`
