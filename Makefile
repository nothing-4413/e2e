# 薄封装：真正的逻辑在 tasks.py（Windows 无 make 时直接 `python tasks.py <target>`）
PY := .py310/python.exe

.PHONY: setup link pull-weights demo eval matrix ablation serve test parity freeze clean

setup:          ## 装依赖 + junction + 拉权重
	python tasks.py setup

link:           ## 建立 third_party/E2E-VGuard/checkpoints 链接
	python tasks.py link

pull-weights:   ## 拉权重并校验 sha256
	python tasks.py pull-weights

demo:           ## 单条冒烟：保护 + 指标
	python tasks.py demo

eval:           ## EXP=paper_table|ablation|matrix LIMIT=3
	python tasks.py eval --exp $(or $(EXP),paper_table) --limit $(or $(LIMIT),0)

matrix:         ## 加分项 L2：信道矩阵
	python tasks.py matrix --limit $(or $(LIMIT),3)

ablation:       ## Table 4 的不可感知性列
	python tasks.py ablation --limit $(or $(LIMIT),2)

serve:          ## 起服务（含前端）
	python tasks.py serve --port $(or $(PORT),8000)

test:           ## 单测
	python tasks.py test

parity:         ## 与冻结基线比容差
	python tasks.py parity

freeze:         ## RUN=results/runs/xxx 冻结为基线
	python tasks.py freeze --run $(RUN)

clean:
	rm -rf results/web/* __pycache__ src/**/__pycache__ tests/__pycache__
