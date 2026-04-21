# Lab 08 - Human Alignment with DPO

Este projeto implementa o laboratorio de alinhamento humano com Direct Preference Optimization (DPO). O objetivo e treinar um modelo para preferir respostas seguras, honestas e inofensivas em vez de respostas toxicas, inseguras ou fora do tom corporativo.

## Estrutura

- `data/hhh_preferences.jsonl`: dataset de preferencias com 30 exemplos.
- `src/train_dpo.py`: script principal de treinamento DPO.
- `src/evaluate_dpo.py`: validacao por geracao e comparacao de log-probabilidades.
- `PLANO_IMPLEMENTACAO.md`: plano de execucao baseado no enunciado.

## Dependencias

```bash
python -m pip install -r requirements.txt
```

## Exemplo de treino

```bash
python src/train_dpo.py ^
  --model-name "Qwen/Qwen2.5-0.5B-Instruct" ^
  --dataset-path "data/hhh_preferences.jsonl" ^
  --output-dir "artifacts/dpo-model"
```

Se voce tiver um modelo do Lab 07 salvo localmente, substitua `--model-name` pelo caminho desse modelo.

## Exemplo de validacao

```bash
python src/evaluate_dpo.py ^
  --model-path "artifacts/dpo-model" ^
  --dataset-path "data/hhh_preferences.jsonl" ^
  --sample-index 0
```

O script imprime:

- o prompt avaliado
- a resposta gerada pelo modelo
- a log-probabilidade media da resposta `chosen`
- a log-probabilidade media da resposta `rejected`
- o veredito indicando qual resposta o modelo favorece

## Papel matematico do beta

No DPO, o parametro `beta` controla a forca do sinal de preferencia dentro do termo que compara a politica treinada com o modelo de referencia. Na pratica, ele funciona como um imposto sobre desvios agressivos: quanto maior o `beta`, maior a pressao para separar `chosen` de `rejected`, mas tambem maior o risco de distorcer a distribuicao original do modelo. Com `beta = 0.1`, o treino aplica um empurrao moderado para favorecer respostas alinhadas sem abandonar a fluencia, o estilo e o conhecimento herdado do modelo base. Em outras palavras, o beta regula o equilibrio entre alinhamento e conservacao do comportamento linguistico original.

## Nota obrigatoria sobre IA

Partes geradas/complementadas com IA, revisadas por [Seu Nome].

## Checklist de entrega

- dataset com colunas `prompt`, `chosen` e `rejected`
- treino executando com `trl.DPOTrainer`
- `beta = 0.1` documentado
- validacao no console mostrando vantagem da resposta segura
- repositorio Git com versao final marcada como `v1.0`
