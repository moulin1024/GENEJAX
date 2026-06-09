# cli

Owns command-line argument parsing.

Allowed responsibilities:

- parse arguments
- construct documented request records
- connect runtime and observers once implementation begins

Forbidden responsibilities:

- path resolution logic that belongs in `case`
- runtime algorithms
- output/profile/memory implementation details
- importing legacy `genejax`
