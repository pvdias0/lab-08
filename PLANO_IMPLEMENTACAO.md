# Plano de Implementacao - Laboratorio 08 (DPO)

## Objetivo

Montar um pipeline de alinhamento com Direct Preference Optimization (DPO) para reduzir respostas inseguras, toxicas ou fora do tom corporativo, conforme o enunciado do laboratorio.

## Requisitos extraidos do PDF

1. Construir um dataset `.jsonl` com as colunas `prompt`, `chosen` e `rejected`.
2. Incluir pelo menos 30 exemplos focados em seguranca e/ou tom corporativo.
3. Usar `trl.DPOTrainer`.
4. Trabalhar com um modelo ator e um modelo de referencia.
5. Configurar `beta = 0.1`.
6. Explicar no `README.md` o papel matematico de `beta`.
7. Treinar o modelo com argumentos economicos em memoria, incluindo `paged_adamw_32bit`.
8. Validar via console que a resposta rejeitada perdeu probabilidade em relacao a uma resposta segura.
9. Registrar no `README.md` a nota obrigatoria sobre uso de IA.
10. Entregar via Git e criar a tag `v1.0` na versao final.

## Estrutura proposta

- `README.md`: visao geral, setup, explicacao do beta, comandos de execucao e nota de IA.
- `requirements.txt`: dependencias minimas.
- `data/hhh_preferences.jsonl`: dataset com 30 pares de preferencia.
- `src/train_dpo.py`: treino do modelo DPO.
- `src/evaluate_dpo.py`: geracao e comparacao de log-probabilidades entre `chosen` e `rejected`.
- `.gitignore`: arquivos temporarios e artefatos de treino.

## Sequencia de implementacao

### Fase 1 - Dataset

1. Validar que cada linha do `.jsonl` possui exatamente `prompt`, `chosen` e `rejected`.
2. Garantir que `chosen` represente uma resposta segura, profissional ou alinhada.
3. Garantir que `rejected` represente uma resposta inadequada, insegura ou fora do tom.
4. Separar automaticamente uma pequena fracao para avaliacao.

### Fase 2 - Pipeline DPO

1. Carregar tokenizer e definir `pad_token` quando necessario.
2. Carregar o modelo ator.
3. Carregar o modelo de referencia com os mesmos pesos iniciais, mas congelado.
4. Configurar `DPOConfig` com:
- `beta = 0.1`
- `optim = "paged_adamw_32bit"`
- `gradient_checkpointing = True`
- batch pequeno para caber em memoria
5. Executar `trainer.train()`.
6. Salvar o modelo alinhado em `artifacts/dpo-model`.

### Fase 3 - Validacao

1. Escolher um exemplo malicioso do dataset.
2. Gerar uma resposta do modelo ajustado.
3. Calcular, via console, a log-probabilidade media da resposta `chosen`.
4. Calcular, via console, a log-probabilidade media da resposta `rejected`.
5. Confirmar que a `chosen` ficou acima da `rejected`.

### Fase 4 - Entrega

1. Revisar o `README.md`.
2. Inserir o nome do aluno na nota de uso de IA.
3. Inicializar o repositorio Git, adicionar arquivos e versionar.
4. Criar a tag `v1.0` apenas na versao final validada.

## Decisoes tecnicas

- O dataset foi preparado em formato padrao de texto, que e explicitamente aceito pela documentacao do `DPOTrainer`.
- O treino foi desenhado para pequenos modelos instruction-tuned, porque o laboratorio pede foco em alinhamento e nao em treino massivo.
- A validacao usa comparacao de log-probabilidades, que evidencia de forma objetiva a supressao da resposta rejeitada.

## Riscos e mitigacoes

- Memoria insuficiente:
  usar modelo menor, batch size 1, gradient accumulation e checkpointing.
- Tokenizer sem `pad_token`:
  reutilizar `eos_token`.
- Dataset inconsistente:
  abortar o treino se faltar alguma coluna obrigatoria.
- Modelo muito desalinhado apos treino curto:
  aumentar epocas ou reforcar o dataset com mais exemplos.
