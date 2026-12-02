.PHONY: install test list reproduce verify
install:   ; pip install -e ".[neural,test]"
test:      ; pytest -q
list:      ; python -m oracle_auth list
reproduce: ; python -m oracle_auth run
verify:    ; python -m oracle_auth run --until verify
