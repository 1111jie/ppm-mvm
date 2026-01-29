from openai import OpenAI
import logging
import subprocess
import numpy as np
import os
from time import time
from typing import List, Dict
import math
import random
from utils.utils import *
import copy
import math
from heapq import nsmallest, nlargest


class PPM:
    def __init__(self, cfg, root_dir) -> None:
        self.cfg = cfg
        self.root_dir = root_dir

        self.mutation_rate = cfg.mutation_rate
        self.iteration = 0
        self.function_evals = 0
        self.elitist = None
        self.best_obj_overall = float("inf")
        self.long_term_reflection_str = ""
        self.best_obj_overall = None
        self.best_code_overall = None
        self.best_code_path_overall = None
        self.mutation_number = 0
        self.subpop_idx = 1

        self.init_prompt()
        self.init_population()

        # 初始化投票系统
        self.init_voting_system()

    def init_prompt(self) -> None:
        self.problem = self.cfg.problem.problem_name
        self.problem_desc = self.cfg.problem.description
        self.problem_size = self.cfg.problem.problem_size
        self.func_name = self.cfg.problem.func_name
        self.obj_type = self.cfg.problem.obj_type
        self.problem_type = self.cfg.problem.problem_type

        #Subpopulation
        self.num_subpops = self.cfg.num_subpops
        self.subpop_size = self.cfg.pop_size

        #Voting
        self.voting_interval = self.cfg.voting_interval
        self.info_exchange_interval = self.cfg.info_exchange_interval

        #Constant Gain Adaptive Mutation Rate 的学习因子
        self.learning_factor = self.cfg.learning_factor
        self.CDA_mutation_rate = self.cfg.CDA_mutation_rate

        # Linear Decay Mutation Rate 的衰减因子
        self.LD_decay_factor = self.cfg.LD_decay_factor

        # Exponential Decay Mutation Rate 的衰减因子
        self.ED_decay_factor = self.cfg.ED_decay_factor

        logging.info("Problem: " + self.problem)
        logging.info("Problem description: " + self.problem_desc)
        logging.info("Function name: " + self.func_name)

        self.prompt_dir = f"{self.root_dir}/prompts"
        self.output_file = f"{self.root_dir}/problems/{self.problem}/gpt.py"
        self.voting_dir = f"{self.root_dir}/voting"

        # Loading all text prompts
        # Problem-specific prompt components
        prompt_path_suffix = "_black_box" if self.problem_type == "black_box" else ""
        problem_prompt_path = f'{self.prompt_dir}/{self.problem}{prompt_path_suffix}'
        self.seed_func = file_to_string(f'{problem_prompt_path}/seed_func.txt')
        self.func_signature = file_to_string(f'{problem_prompt_path}/func_signature.txt')
        self.func_desc = file_to_string(f'{problem_prompt_path}/func_desc.txt')
        if os.path.exists(f'{problem_prompt_path}/external_knowledge.txt'):
            self.external_knowledge = file_to_string(f'{problem_prompt_path}/external_knowledge.txt')
            self.long_term_reflection_str = self.external_knowledge
        else:
            self.external_knowledge = ""

        # Common prompts
        self.system_generator_prompt = file_to_string(f'{self.prompt_dir}/common/system_generator.txt')
        self.system_reflector_prompt = file_to_string(f'{self.prompt_dir}/common/system_reflector.txt')
        self.user_reflector_st_prompt = file_to_string(
            f'{self.prompt_dir}/common/user_reflector_st.txt') if self.problem_type != "black_box" else file_to_string(
            f'{self.prompt_dir}/common/user_reflector_st_black_box.txt')  # shrot-term reflection
        self.user_reflector_lt_prompt = file_to_string(
            f'{self.prompt_dir}/common/user_reflector_lt.txt')  # long-term reflection
        self.crossover_prompt = file_to_string(f'{self.prompt_dir}/common/crossover.txt')
        self.mutataion_prompt = file_to_string(f'{self.prompt_dir}/common/mutation.txt')
        self.user_generator_prompt = file_to_string(f'{self.prompt_dir}/common/user_generator.txt').format(
            func_name=self.func_name,
            problem_desc=self.problem_desc,
            func_desc=self.func_desc,
        )
        self.seed_prompt = file_to_string(f'{self.prompt_dir}/common/seed.txt').format(
            seed_func=self.seed_func,
            func_name=self.func_name,
        )

        # Flag to print prompts
        self.print_crossover_prompt = True  # Print crossover prompt for the first iteration
        self.print_mutate_prompt = True  # Print mutate prompt for the first iteration
        self.print_short_term_reflection_prompt = True  # Print short-term reflection prompt for the first iteration
        self.print_long_term_reflection_prompt = True  # Print long-term reflection prompt for the first iteration

    def init_population(self) -> None:
        # Evaluate the seed function, and set it as Elite
        logging.info("Evaluating seed function...")
        code = extract_code_from_generator(self.seed_func).replace("v1", "v2")
        logging.info("Seed function code: \n" + code)
        seed_ind = {
            "stdout_filepath": f"problem_iter{self.iteration}_stdout0.txt",
            "code_path": f"problem_iter{self.iteration}_code0.py",
            "code": code,
            "response_id": 0,
        }
        self.seed_ind = seed_ind
        self.population = self.evaluate_population([seed_ind])

        # If seed function is invalid, stop
        if not self.seed_ind["exec_success"]:
            raise RuntimeError(f"Seed function is invalid. Please check the stdout file in {os.getcwd()}.")

        self.update_iter()

        # Generate responses
        system = self.system_generator_prompt
        user = self.user_generator_prompt + "\n" + self.seed_prompt + "\n" + self.long_term_reflection_str
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        logging.info("Initial Population Prompt: \nSystem Prompt: \n" + system + "\nUser Prompt: \n" + user)

        responses = multi_chat_completion([messages], self.cfg.init_pop_size, self.cfg.model,
                                          self.cfg.temperature + 0.3)  # Increase the temperature for diverse initial population
        population = [self.response_to_individual(response, response_id) for response_id, response in
                      enumerate(responses)]

        # Run code and evaluate population
        population = self.evaluate_population(population)

        # Update iteration
        self.population = population
        self.update_iter()

    def init_voting_system(self):
        """初始化投票系统"""
        # 定义参与投票的模型
        self.analyst_models = self.cfg.analyst_models  # 2-3个分析师
        self.judge_models = self.cfg.judge_models # 3-4个裁判
        self.integrator_model = self.cfg.integrator_model

        # 初始化投票客户端
        from utils.utils import init_voting_clients
        all_models = list(set(self.analyst_models + self.judge_models + [self.integrator_model]))
        self.voting_clients = init_voting_clients(all_models)
        self.judge_clients = self.voting_clients  # 共用客户端

        # 投票相关的提示词
        self.init_voting_prompts()

    def init_voting_prompts(self):
        """初始化投票相关的提示词"""
        # 种群分层分析师的系统提示词
        self.population_analyst_system = file_to_string(f"{self.voting_dir}/population_analyst_system.txt")

        # 种群分层分析师的用户提示词模板
        self.population_analyst_user = file_to_string(f"{self.voting_dir}/population_analyst_user.txt")

        # 策略整合师的系统提示词
        self.strategy_integrator_system = file_to_string(f"{self.voting_dir}/strategy_integrator_system.txt")

        # 策略整合师的用户提示词模板
        self.strategy_integrator_user = file_to_string(f"{self.voting_dir}/strategy_integrator_user.txt")

        # 投票裁判的系统提示词
        self.voting_judge_system =file_to_string(f"{self.voting_dir}/voting_judge_system.txt")

        # 投票裁判的用户提示词模板
        self.voting_judge_user = file_to_string(f"{self.voting_dir}/voting_judge_user.txt")


    def stratify_population_by_performance(self, subpopulation):
        """按性能百分比对种群进行分层"""
        valid_individuals = [ind for ind in subpopulation if ind["exec_success"]]

        if len(valid_individuals) == 0:
            return None, None, None, {
                "total_population": len(subpopulation),
                "valid_count": 0,
                "performance_range": "No valid individuals",
                "best_performance": "N/A",
                "worst_performance": "N/A",
                "average_performance": "N/A",
                "error": "No valid individuals for stratification"
            }

        # 按目标值排序（最优到最差）
        sorted_individuals = sorted(valid_individuals, key=lambda x: x["obj"])

        total_valid = len(sorted_individuals)

        # 计算分层边界
        top_25_count = max(1, int(total_valid * 0.25))
        bottom_25_count = max(1, int(total_valid * 0.25))
        middle_50_count = total_valid - top_25_count - bottom_25_count

        # 分层
        top_performers = sorted_individuals[:top_25_count]
        bottom_performers = sorted_individuals[-bottom_25_count:]
        middle_performers = sorted_individuals[top_25_count:top_25_count + middle_50_count]

        # 生成基本信息
        objectives = [ind["obj"] for ind in sorted_individuals]
        summary_info = {
            "total_population": len(subpopulation),
            "valid_count": total_valid,
            "performance_range": f"{min(objectives):.4f} to {max(objectives):.4f}",
            "best_performance": f"{min(objectives):.4f}",
            "worst_performance": f"{max(objectives):.4f}",
            "average_performance": f"{sum(objectives) / len(objectives):.4f}"
        }

        return top_performers, middle_performers, bottom_performers, summary_info

    def format_tier_for_llm(self, individuals, tier_name, max_examples=3):
        """格式化某层个体供LLM分析，只显示代码和性能"""
        if not individuals or len(individuals) == 0:
            return f"\n=== {tier_name} ===\nNo individuals available in this tier\n\n"

        # 获取性能范围
        objectives = [ind["obj"] for ind in individuals]
        min_obj, max_obj = min(objectives), max(objectives)

        tier_text = f"\n=== {tier_name} ===\n"
        tier_text += f"Count: {len(individuals)} individuals\n"
        tier_text += f"Performance range: {min_obj:.4f} to {max_obj:.4f}\n\n"

        # 选择代表性样本（最多max_examples个）
        if len(individuals) <= max_examples:
            selected_individuals = individuals
        else:
            # 均匀采样：最好的、中等的、相对较差的
            step = len(individuals) // max_examples
            selected_individuals = [individuals[i * step] for i in range(max_examples)]

        tier_text += "Representative algorithms:\n\n"

        for i, ind in enumerate(selected_individuals):
            tier_text += f"Algorithm {i + 1} (Performance: {ind['obj']:.4f}):\n"
            tier_text += "```python\n"
            # 确保有filter_code函数，如果没有就直接使用原始代码
            try:
                tier_text += filter_code(ind["code"])
            except NameError:
                # 如果filter_code函数不存在，直接使用原始代码
                tier_text += ind["code"]
            tier_text += "\n```\n\n"

        return tier_text

    def get_stratified_analysis_from_llms(self, top_performers, middle_performers, bottom_performers, summary_info):
        """从多个LLM获取基于代码的分层分析"""

        # 检查是否有错误
        if summary_info.get("error"):
            logging.error(f"Cannot perform stratified analysis: {summary_info['error']}")
            return {}, summary_info

        # 格式化各层级的代码展示
        tier_algorithms = ""
        tier_algorithms += self.format_tier_for_llm(top_performers, "TOP PERFORMERS (Top 25%)")
        tier_algorithms += self.format_tier_for_llm(middle_performers, "MIDDLE PERFORMERS (Middle 50%)")
        tier_algorithms += self.format_tier_for_llm(bottom_performers, "BOTTOM PERFORMERS (Bottom 25%)")

        # 构建发送给LLM的提示词
        user_prompt = self.population_analyst_user.format(
            problem_desc=self.problem_desc,
            func_name=self.func_name,
            total_population=summary_info["total_population"],
            valid_count=summary_info["valid_count"],
            performance_range=summary_info["performance_range"],
            best_performance=summary_info["best_performance"],
            worst_performance=summary_info["worst_performance"],
            average_performance=summary_info["average_performance"],
            tier_algorithms=tier_algorithms
        )

        messages = [
            {"role": "system", "content": self.population_analyst_system},
            {"role": "user", "content": user_prompt}
        ]

        # 发送给2-3个不同的LLM进行分析
        analyst_models = self.analyst_models  # 可配置

        analyst_responses = {}
        for model in analyst_models:
            if model in self.voting_clients:
                try:
                    response = voting_chat_completion( self.voting_clients[model],
                                                       model,messages, temperature=0.3 )
                    if response:
                        analyst_responses[model] = response
                        logging.info(f"Received analysis from {model} for stratified population,response :\n {response}")
                except Exception as e:
                    logging.warning(f"Analyst model {model} failed: {e}")

        return analyst_responses, summary_info

    def integrate_analyst_proposals(self, analyst_responses, summary_info):
        """整合分析师提案"""
        if not analyst_responses:
            logging.info(f" NO analyst_responses")
            return None

        # 解析分析师提案
        all_proposals = []
        for model, response in analyst_responses.items():
            proposals = self.extract_analyst_proposals(response, model)
            all_proposals.extend(proposals)
            #logging.info(f"all_proposals: {all_proposals}")

        if not all_proposals:
            logging.info(f" NO all_proposals")
            return None

        # 构建整合提示词
        analyst_proposals_text = ""
        for i, proposal in enumerate(all_proposals):
            analyst_proposals_text += f"\nProposal {i + 1} (from {proposal['source_model']}):\n"
            analyst_proposals_text += f"Direction: {proposal['direction']}\n"
            analyst_proposals_text += f"Code Analysis: {proposal['code_analysis']}\n"
            analyst_proposals_text += f"Strategic Insight: {proposal['strategic_insight']}\n"
            analyst_proposals_text += f"Implementation Guidance: {proposal['implementation_guidance']}\n"
            analyst_proposals_text += "-" * 50 + "\n"

        population_summary = f"""
            Total Population: {summary_info['total_population']} (Valid: {summary_info['valid_count']})
            Performance Range: {summary_info['performance_range']}
            Best Performance: {summary_info['best_performance']}
            Average Performance: {summary_info['average_performance']}
            Worst Performance: {summary_info['worst_performance']}
            """

        user_prompt = self.strategy_integrator_user.format(
            problem_desc=self.problem_desc,
            population_summary=population_summary,
            analyst_proposals=analyst_proposals_text
        )

        messages = [
            {"role": "system", "content": self.strategy_integrator_system},
            {"role": "user", "content": user_prompt}
        ]
        #logging.info(f"Strategy integrator prompt:\n {messages}")

        # 使用单个高质量模型进行整合
        integrator_model = self.integrator_model  # 可配置
        if integrator_model in self.voting_clients:
            try:
                integrated_response = voting_chat_completion(self.voting_clients[integrator_model],
                                                             integrator_model,messages,temperature=0.2)
                logging.info(f"integrated_response: \n{integrated_response}\n")
                return integrated_response
            except Exception as e:
                logging.error(f"Strategy integration failed: {e}")
                return None
        else:
            try:
                fallback_model = 'deepseek-v3'
                integrated_response = voting_chat_completion(self.voting_clients[integrator_model],
                                                             fallback_model ,messages,temperature=0.2)
                logging.info(f"integrated_response: \n{integrated_response}\n")
                return integrated_response
            except Exception as e:
                logging.error(f"Strategy integration failed: {e}")
                return None
        logging.info(f" NO integrated_response")

        return None

    def extract_analyst_proposals(self, response, source_model):
        """从分析师响应中提取提案"""
        proposals = []

        import re

        # 匹配简化的分析师提案格式
        pattern = r'Direction \d+: (.+?)\nCode Analysis: (.+?)\nStrategic Insight: (.+?)\nImplementation Guidance: (.+?)(?=\n\nDirection|\n$|$)'
        matches = re.findall(pattern, response, re.DOTALL)

        for match in matches:
            proposal = {
                'direction': match[0].strip(),
                'code_analysis': match[1].strip(),
                'strategic_insight': match[2].strip(),
                'implementation_guidance': match[3].strip(),
                'source_model': source_model
            }
            proposals.append(proposal)

        return proposals

    def extract_integrated_strategies(self, integrated_response):
        """从整合响应中提取策略"""
        if not integrated_response:
            return []

        strategies = []

        import re

        # 匹配整合策略格式
        pattern = r'Integrated Strategy \d+: (.+?)\nSynthesis: (.+?)\nImplementation: (.+?)\nRationale: (.+?)(?=\n\nIntegrated Strategy|\n$|$)'
        matches = re.findall(pattern, integrated_response, re.DOTALL)

        for match in matches:
            strategy = {
                'name': match[0].strip(),
                'synthesis': match[1].strip(),
                'implementation': match[2].strip(),
                'rationale': match[3].strip()
            }
            strategies.append(strategy)

        return strategies

    def conduct_voting_on_strategies(self, integrated_strategies, summary_info):
        """对整合策略进行投票"""
        if not integrated_strategies:
            return None, None

        # 构建策略描述
        strategies_text = ""
        for i, strategy in enumerate(integrated_strategies):
            strategies_text += f"\nStrategy {i + 1}: {strategy['name']}\n"
            strategies_text += f"Synthesis: {strategy['synthesis']}\n"
            strategies_text += f"Implementation: {strategy['implementation']}\n"
            strategies_text += f"Rationale: {strategy['rationale']}\n"
            strategies_text += "-" * 50 + "\n"

        population_status = f"""
    Total Population: {summary_info['total_population']} (Valid: {summary_info['valid_count']})
    Performance Range: {summary_info['performance_range']} (Best: {summary_info['best_performance']}, Worst: {summary_info['worst_performance']})
    Average Performance: {summary_info['average_performance']}
    """

        user_prompt = self.voting_judge_user.format(
            problem_desc=self.problem_desc,
            population_status=population_status,
            strategies=strategies_text
        )

        messages = [
            {"role": "system", "content": self.voting_judge_system},
            {"role": "user", "content": user_prompt}
        ]
        logging.info(f"Voting judge prompt:\n {messages}")

        # 发送给3-4个LLM进行投票
        judge_models = self.judge_models  # 可配置
        judge_responses = {}

        for model in judge_models:
            if model in self.judge_clients:
                try:
                    response = voting_chat_completion(self.judge_clients[model],model,
                                                      messages, temperature=0.2)
                    if response:
                        judge_responses[model] = response
                        logging.info(f"Received voting result from judge {model}")
                except Exception as e:
                    logging.warning(f"Judge model {model} failed: {e}")

        return judge_responses, integrated_strategies

    def parse_voting_results(self, judge_responses, strategies):
        """解析投票结果"""
        strategy_scores = {}
        strategy_votes = {}

        for model, response in judge_responses.items():
            scores, recommended = self.extract_judge_scores(response, strategies)

            for i, strategy in enumerate(strategies):
                strategy_name = strategy['name']

                if strategy_name not in strategy_scores:
                    strategy_scores[strategy_name] = []
                    strategy_votes[strategy_name] = []

                if i < len(scores):
                    strategy_scores[strategy_name].append(scores[i])

                # 检查是否被推荐
                if recommended and strategy_name == recommended:
                    strategy_votes[strategy_name].append(1)
                else:
                    strategy_votes[strategy_name].append(0)

        return strategy_scores, strategy_votes

    def extract_judge_scores(self, response, strategies):
        """从裁判响应中提取分数"""
        scores = []
        recommended_strategy = None

        import re

        # 提取推荐策略
        recommended_match = re.search(r'Recommended Strategy: (.+?)\n', response)
        if recommended_match:
            recommended_strategy = recommended_match.group(1).strip()

        # 提取各策略评分
        for strategy in strategies:
            strategy_name = strategy['name']

            # 查找该策略的评分
            pattern = f"Strategy \\d+: {re.escape(strategy_name)}.*?Effectiveness: (\\d).*?Innovation: (\\d).*?Feasibility: (\\d).*?Coherence: (\\d).*?Overall Rating: ([\\d\\.]+)"
            match = re.search(pattern, response, re.DOTALL)

            if match:
                effectiveness = int(match.group(1))
                innovation = int(match.group(2))
                feasibility = int(match.group(3))
                coherence = int(match.group(4))
                overall = float(match.group(5))

                scores.append({
                    'effectiveness': effectiveness,
                    'innovation': innovation,
                    'feasibility': feasibility,
                    'coherence': coherence,
                    'overall': overall
                })
            else:
                # 默认分数
                scores.append({
                    'effectiveness': 3,
                    'innovation': 3,
                    'feasibility': 3,
                    'coherence': 3,
                    'overall': 3.0
                })

        return scores, recommended_strategy

    def select_winning_strategy(self, strategy_scores, strategy_votes, strategies):
        """选择获胜策略"""
        if not strategy_scores:
            return None, None

        final_rankings = {}

        for strategy_name in strategy_scores:
            scores_list = strategy_scores[strategy_name]
            votes_list = strategy_votes[strategy_name]

            if scores_list:
                # 计算平均分数
                avg_effectiveness = sum(s['effectiveness'] for s in scores_list) / len(scores_list)
                avg_innovation = sum(s['innovation'] for s in scores_list) / len(scores_list)
                avg_feasibility = sum(s['feasibility'] for s in scores_list) / len(scores_list)
                avg_coherence = sum(s['coherence'] for s in scores_list) / len(scores_list)
                avg_overall = sum(s['overall'] for s in scores_list) / len(scores_list)

                # 计算推荐率
                recommendation_rate = sum(votes_list) / len(votes_list) if votes_list else 0

                # 综合得分：平均分 + 推荐权重
                final_score = avg_overall + recommendation_rate * 2.0

                final_rankings[strategy_name] = {
                    'final_score': final_score,
                    'avg_effectiveness': avg_effectiveness,
                    'avg_innovation': avg_innovation,
                    'avg_feasibility': avg_feasibility,
                    'avg_coherence': avg_coherence,
                    'avg_overall': avg_overall,
                    'recommendation_rate': recommendation_rate,
                    'vote_count': len(scores_list)
                }

        if not final_rankings:
            return None, None

        # 选择得分最高的策略
        winning_strategy_name = max(final_rankings.keys(),
                                    key=lambda x: final_rankings[x]['final_score'])

        # 找到完整的策略信息
        winning_strategy = None
        for strategy in strategies:
            if strategy['name'] == winning_strategy_name:
                winning_strategy = strategy
                break

        return winning_strategy, final_rankings[winning_strategy_name]

    def voting_mechanism(self, subpopulation, subpop_idx):
        """完整的分层投票机制"""
        logging.info(f"Starting stratified voting mechanism for subpopulation {subpop_idx + 1}...")

        try:
            # 1. 按性能分层
            top_performers, middle_performers, bottom_performers, summary_info = self.stratify_population_by_performance(
                subpopulation)

            if summary_info.get("error"):
                logging.warning(f"Cannot stratify subpopulation {subpop_idx + 1}: {summary_info['error']}")
                return None

            logging.info(
                f"Subpopulation {subpop_idx + 1} stratified: Top={len(top_performers) if top_performers else 0}, Middle={len(middle_performers) if middle_performers else 0}, Bottom={len(bottom_performers) if bottom_performers else 0}")

            # 2. 获取分层分析（2-3个LLM）
            analyst_responses, analysis_context = self.get_stratified_analysis_from_llms(
                top_performers, middle_performers, bottom_performers, summary_info
            )

            if not analyst_responses:
                logging.warning(f"No analyst responses for subpopulation {subpop_idx + 1}")
                return None

            logging.info(f"Received {len(analyst_responses)} analyst responses for subpopulation {subpop_idx + 1}")

            # 3. 整合分析师提案
            integrated_response = self.integrate_analyst_proposals(analyst_responses, analysis_context)

            if not integrated_response:
                logging.warning(f"Failed to integrate proposals for subpopulation {subpop_idx + 1}")
                return None

            # 4. 提取整合策略
            integrated_strategies = self.extract_integrated_strategies(integrated_response)

            if not integrated_strategies:
                logging.warning(f"No integrated strategies extracted for subpopulation {subpop_idx + 1}")
                return None

            logging.info(
                f"Generated {len(integrated_strategies)} integrated strategies for subpopulation {subpop_idx + 1}")

            # 5. 投票评估（3-4个LLM）
            judge_responses, strategies = self.conduct_voting_on_strategies(integrated_strategies, analysis_context)

            if not judge_responses:
                logging.warning(f"No judge responses for subpopulation {subpop_idx + 1}")
                return None

            logging.info(f"Received {len(judge_responses)} judge votes for subpopulation {subpop_idx + 1}")

            # 6. 解析投票结果
            strategy_scores, strategy_votes = self.parse_voting_results(judge_responses, strategies)

            # 7. 选择获胜策略
            winning_strategy, winning_scores = self.select_winning_strategy(strategy_scores, strategy_votes, strategies)

            if winning_strategy:
                logging.info(f"Winning strategy for subpopulation {subpop_idx + 1}: {winning_strategy['name']}")
                logging.info(
                    f"Final score: {winning_scores['final_score']:.2f}, Recommendation rate: {winning_scores['recommendation_rate']:.2f}")

                # 8. 保存详细结果
                self.save_stratified_voting_results(
                    subpop_idx, analyst_responses, integrated_response,
                    strategies, judge_responses, strategy_scores, strategy_votes,
                    winning_strategy, winning_scores, analysis_context
                )

                return winning_strategy
            else:
                logging.warning(f"No winning strategy selected for subpopulation {subpop_idx + 1}")
                return None

        except Exception as e:
            logging.error(f"Stratified voting mechanism failed for subpopulation {subpop_idx + 1}: {e}")
            import traceback
            logging.error(traceback.format_exc())
            return None

    def save_stratified_voting_results(self, subpop_idx, analyst_responses, integrated_response,
                                       strategies, judge_responses, strategy_scores, strategy_votes,
                                       winning_strategy, winning_scores, summary_info):
        """保存简化的分层投票结果"""
        filename = f"problem_iter{self.iteration}_subpopulation {self.subpop_idx}_subpop{subpop_idx + 1}_stratified_voting_results.txt"

        with open(filename, 'w', encoding='utf-8') as f:
            f.write(f"Stratified Voting Results for Iteration {self.iteration}, Subpopulation {subpop_idx + 1}\n")
            f.write("=" * 80 + "\n\n")

            # 写入基本信息
            f.write("POPULATION OVERVIEW:\n")
            f.write(f"Total Population: {summary_info['total_population']}\n")
            f.write(f"Valid Algorithms: {summary_info['valid_count']}\n")
            f.write(f"Performance Range: {summary_info['performance_range']}\n")
            f.write(f"Best Performance: {summary_info['best_performance']}\n")
            f.write(f"Average Performance: {summary_info['average_performance']}\n")
            f.write(f"Worst Performance: {summary_info['worst_performance']}\n\n")

            # 写入分析师响应
            f.write("ANALYST RESPONSES:\n")
            for model, response in analyst_responses.items():
                f.write(f"\n--- Analyst: {model} ---\n")
                f.write(response)
                f.write("\n")

            # 写入整合策略
            f.write("\nSTRATEGY INTEGRATION:\n")
            f.write(integrated_response)
            f.write("\n\n")

            # 写入投票结果
            f.write("JUDGE VOTING RESULTS:\n")
            for model, response in judge_responses.items():
                f.write(f"\n--- Judge: {model} ---\n")
                f.write(response)
                f.write("\n")

            # 写入最终统计
            f.write("\nFINAL SCORING SUMMARY:\n")
            for strategy_name, scores in strategy_scores.items():
                votes = strategy_votes.get(strategy_name, [])
                f.write(f"\n{strategy_name}:\n")
                f.write(f"  Number of judges: {len(scores)}\n")
                if scores:
                    avg_effectiveness = sum(s['effectiveness'] for s in scores) / len(scores)
                    avg_innovation = sum(s['innovation'] for s in scores) / len(scores)
                    avg_feasibility = sum(s['feasibility'] for s in scores) / len(scores)
                    avg_coherence = sum(s['coherence'] for s in scores) / len(scores)
                    avg_overall = sum(s['overall'] for s in scores) / len(scores)

                    f.write(f"  Average Effectiveness: {avg_effectiveness:.2f}\n")
                    f.write(f"  Average Innovation: {avg_innovation:.2f}\n")
                    f.write(f"  Average Feasibility: {avg_feasibility:.2f}\n")
                    f.write(f"  Average Coherence: {avg_coherence:.2f}\n")
                    f.write(f"  Average Overall: {avg_overall:.2f}\n")

                if votes:
                    recommendation_rate = sum(votes) / len(votes)
                    f.write(f"  Recommendation Rate: {recommendation_rate:.2f} ({sum(votes)}/{len(votes)})\n")

            # 写入获胜策略
            f.write(f"\n" + "=" * 50 + "\n")
            f.write(f"WINNING STRATEGY: {winning_strategy['name']}\n")
            f.write(f"Final Score: {winning_scores['final_score']:.2f}\n")
            f.write(f"Average Overall Score: {winning_scores['avg_overall']:.2f}\n")
            f.write(f"Recommendation Rate: {winning_scores['recommendation_rate']:.2f}\n")
            f.write(f"\nSynthesis: {winning_strategy['synthesis']}\n")
            f.write(f"Implementation: {winning_strategy['implementation']}\n")
            f.write(f"Rationale: {winning_strategy['rationale']}\n")

    def format_stratified_optimization_direction(self, winning_strategy):
        """格式化分层优化方向"""
        if not winning_strategy:
            return ""

        direction_text = f"\n--- Population Optimization Strategy (Code-Based Multi-LLM Analysis) ---\n"
        direction_text += f"Selected Strategy: {winning_strategy['name']}\n"
        direction_text += f"Strategic Approach: {winning_strategy['synthesis']}\n"
        direction_text += f"Implementation Focus: {winning_strategy['implementation']}\n"
        direction_text += f"Evolutionary Rationale: {winning_strategy['rationale']}\n"
        direction_text += f"Application: Use this strategy to guide crossover and mutation in the next generation.\n"
        direction_text += "--- End Population Optimization Strategy ---\n"
        return direction_text

    def response_to_individual(self, response: str, response_id: int, file_name: str = None) -> dict:
        """
        Convert response to individual
        """
        # 1. 保存原始回复 (这是你看到的 .txt 文件，用于调试对话历史)
        file_name = f"problem_iter{self.iteration}_subpopulation {self.subpop_idx}_response{response_id}.txt" if file_name is None else file_name + ".txt"

        # 强制使用 utf-8，防止 Windows 下出现编码错误
        with open(file_name, 'w', encoding='utf-8') as file:
            file.writelines(response + '\n')

        code = extract_code_from_generator(response)

        # Extract code and description from response
        std_out_filepath = f"problem_iter{self.iteration}_subpopulation {self.subpop_idx}_stdout{response_id}.txt" if file_name is None else file_name + "_stdout.txt"

        # 定义代码文件的名字 (.py)
        code_filename = f"problem_iter{self.iteration}_subpopulation{self.subpop_idx}_code{response_id}.py"

        individual = {
            "stdout_filepath": std_out_filepath,
            "code_path": code_filename,  # 日志里记录的名字
            "code": code,
            "response_id": response_id,
        }

        # =======================================================
        # 🚨【核心修复】: 必须把代码真正写入到 .py 文件中！🚨
        # 原来的代码里缺了这一步，导致硬盘上只有 .txt，没有 .py
        # =======================================================
        if code:
            with open(code_filename, 'w', encoding='utf-8') as f:
                f.write(code)

        return individual

    def mark_invalid_individual(self, individual: dict, traceback_msg: str) -> dict:
        """
        Mark an individual as invalid.
        """
        individual["exec_success"] = False
        individual["obj"] = float("inf")
        individual["traceback_msg"] = traceback_msg
        return individual

    def evaluate_population(self, population: list[dict]) -> list[float]:
        """
        Evaluate population by running code in parallel and computing objective values.
        """
        inner_runs = []
        # Run code to evaluate
        for response_id in range(len(population)):
            self.function_evals += 1
            # Skip if response is invalid
            if population[response_id]["code"] is None: #如果个体的代码为 None，调用 mark_invalid_individual 方法标记为无效，
                # 并将 None 添加到 inner_runs 列表中，然后跳过当前个体。
                population[response_id] = self.mark_invalid_individual(population[response_id], "Invalid response!")
                inner_runs.append(None)
                continue

            logging.info(f"Iteration {self.iteration}: Subpopulation {self.subpop_idx}--Running Code {response_id}")

            try:
                process = self._run_code(population[response_id], response_id)
                inner_runs.append(process)
            except Exception as e:  # If code execution fails
                logging.info(f"Error for response_id {response_id}: {e}")
                population[response_id] = self.mark_invalid_individual(population[response_id], str(e))
                inner_runs.append(None)

        # Update population with objective values
        for response_id, inner_run in enumerate(inner_runs):
            if inner_run is None:  # If code execution fails, skip
                continue
            try:
                inner_run.communicate(timeout=self.cfg.timeout)  # Wait for code execution to finish
            except subprocess.TimeoutExpired as e:
                logging.info(f"Error for response_id {response_id}: {e}")
                population[response_id] = self.mark_invalid_individual(population[response_id], str(e))
                inner_run.kill()
                continue

            individual = population[response_id]
            stdout_filepath = individual["stdout_filepath"]
            with open(stdout_filepath, 'r') as f:  # read the stdout file
                stdout_str = f.read()
            traceback_msg = filter_traceback(stdout_str)

            individual = population[response_id]
            # Store objective value for each individual
            if traceback_msg == '':  # If execution has no error
                try:
                    individual["obj"] = float(stdout_str.split('\n')[-2]) if self.obj_type == "min" else -float(
                        stdout_str.split('\n')[-2])
                    individual["exec_success"] = True
                except:
                    population[response_id] = self.mark_invalid_individual(population[response_id],
                                                                           "Invalid std out / objective value!")
            else:  # Otherwise, also provide execution traceback error feedback
                population[response_id] = self.mark_invalid_individual(population[response_id], traceback_msg)

            logging.info(f"Iteration {self.iteration}, subpopulation {self.subpop_idx}---response_id {response_id}: Objective value: {individual['obj']}")

        return population

    def _run_code(self, individual: dict, response_id) -> subprocess.Popen:
        """
        Write code into a file and run eval script.
        """
        logging.debug(f"Iteration {self.iteration}: Subpopulation {self.subpop_idx}---Processing Code Run {response_id}")

        with open(self.output_file, 'w',encoding='utf-8') as file:
            file.writelines(individual["code"] + '\n')

        # Execute the python file with flags
        with open(individual["stdout_filepath"], 'w',encoding='utf-8') as f:
            eval_file_path = f'{self.root_dir}/problems/{self.problem}/eval.py' if self.problem_type != "black_box" else f'{self.root_dir}/problems/{self.problem}/eval_black_box.py'
            process = subprocess.Popen(['python', '-u', eval_file_path, f'{self.problem_size}', self.root_dir, "train"],
                                       stdout=f, stderr=f)
        #确定要运行的评估脚本的路径，并使用 subprocess.Popen 启动进程执行该脚本，将标准输出和错误输出重定向到 stdout_filepath 文件。
        block_until_running(individual["stdout_filepath"], log_status=True, iter_num=self.iteration,
                            response_id=response_id)
        return process

    def update_iter(self) -> None:
        """
        Update after each iteration
        """
        population = self.population
        objs = [individual["obj"] for individual in population]
        best_obj, best_sample_idx = min(objs), np.argmin(np.array(objs))

        # update best overall
        if self.best_obj_overall is None or best_obj < self.best_obj_overall:
            self.best_obj_overall = best_obj
            self.best_code_overall = population[best_sample_idx]["code"]
            self.best_code_path_overall = population[best_sample_idx]["code_path"]

        # update elitist
        if self.elitist is None or best_obj < self.elitist["obj"]:
            self.elitist = population[best_sample_idx]
            logging.info(f"Iteration {self.iteration}: Elitist: {self.elitist['obj']}")

        logging.info(f"Iteration {self.iteration} finished...")
        logging.info(f"Best obj: {self.best_obj_overall}, Best Code Path: {self.best_code_path_overall}")
        logging.info(f"Function Evals: {self.function_evals}")
        self.iteration += 1

    def rank_select(self, population: list[dict]) -> list[dict]:
        """
        Rank-based selection, select individuals with probability proportional to their rank.
        """
        if self.problem_type == "black_box":
            population = [individual for individual in population if
                          individual["exec_success"] and individual["obj"] < self.seed_ind["obj"]]
        else:
            population = [individual for individual in population if individual["exec_success"]]
        if len(population) < 2:
            return None
        # Sort population by objective value
        population = sorted(population, key=lambda x: x["obj"])
        ranks = [i for i in range(len(population))]
        probs = [1 / (rank + 1 + len(population)) for rank in ranks]
        # Normalize probabilities
        probs = [prob / sum(probs) for prob in probs]
        selected_population = []
        trial = 0
        while len(selected_population) < 2 * self.cfg.pop_size:
            trial += 1
            parents = np.random.choice(population, size=2, replace=False, p=probs)
            if parents[0]["obj"] != parents[1]["obj"]:
                selected_population.extend(parents)
            if trial > 1000:
                return None
        return selected_population

    def random_select_v0(self, population: list[dict]) -> list[dict]:
        """
        Random selection, select individuals with equal probability.
        """
        selected_population = []
        # Eliminate invalid individuals
        if self.problem_type == "black_box":
            population = [individual for individual in population if
                          individual["exec_success"] and individual["obj"] < self.seed_ind["obj"]]
        else:
            population = [individual for individual in population if individual["exec_success"]]
        print("len(population):",len(population))
        if len(population) < 2:
            print("=========== population < 2 =============")
            return None

        trial = 0
        while len(selected_population) < 2 * self.cfg.pop_size:
            trial += 1
            parents = np.random.choice(population, size=2, replace=False)
            # If two parents have the same objective value, consider them as identical; otherwise, add them to the selected population
            if parents[0]["obj"] != parents[1]["obj"]:
                selected_population.extend(parents)
            if trial > 1000:
                return None
        return selected_population

    def random_select(self, population: list[dict]) -> list[dict]:
        """
        Random selection, select individuals with equal probability.
        在同质化情况下也能继续选出父代。
        """
        selected_population = []

        # 仅保留有效个体
        if self.problem_type == "black_box":
            population = [ind for ind in population
                          if ind["exec_success"] and ind["obj"] < self.seed_ind["obj"]]
        else:
            population = [ind for ind in population if ind["exec_success"]]

        if len(population) < 2:
            return None

        # 归一化代码（去掉空白和注释，以降低“相同代码”的假阳性）
        def norm_code(code: str) -> str:
            try:
                c = filter_code(code)
            except NameError:
                c = code or ""
            # 粗暴规整：去空白、统一小写
            return "".join(c.split()).lower()

        norm_cache = {}
        for ind in population:
            code = ind.get("code") or ""
            norm_cache[id(ind)] = norm_code(code)

        def distinct(a, b):
            # 只要 obj 不同 或 代码串不同，就当作不同父代
            if a["obj"] != b["obj"]:
                return True
            return norm_cache[id(a)] != norm_cache[id(b)]

        trial = 0
        max_trials = 2000
        target = 2 * self.cfg.pop_size

        while len(selected_population) < target and trial < max_trials:
            trial += 1
            parents = np.random.choice(population, size=2, replace=False)
            if distinct(parents[0], parents[1]):
                selected_population.extend(parents)

        # 兜底：如果还是不够，就放宽条件（允许重复 obj 和代码，但避免完全同一对象）
        if len(selected_population) < target:
            remain = target - len(selected_population)
            # 允许带放回抽样
            extra = []
            for _ in range(remain // 2 + 1):
                p1 = random.choice(population)
                p2 = random.choice(population)
                # 避免完全同一引用（至少不是同一 id）
                if id(p1) != id(p2):
                    extra.extend([p1, p2])
            selected_population.extend(extra[:remain])

        return selected_population if len(selected_population) >= 2 else None

    def gen_short_term_reflection_prompt(self, ind1: dict, ind2: dict) -> tuple[list[dict], str, str]:
        """
        Short-term reflection before crossovering two individuals.
        """

        def norm_code(code: str) -> str:
            try:
                c = filter_code(code)
            except NameError:
                c = code or ""
            return "".join(c.split()).lower()

        # 允许 obj 相等；优先按 obj 比较，其次用代码差异打破平局
        if ind1["obj"] < ind2["obj"]:
            better_ind, worse_ind = ind1, ind2
        elif ind1["obj"] > ind2["obj"]:
            better_ind, worse_ind = ind2, ind1
        else:
            # obj 相等，按代码指纹/长度打破；若仍相同则随机打破（但固定种子保证可复现）
            code1 = norm_code(ind1.get("code") or "")
            code2 = norm_code(ind2.get("code") or "")
            if code1 != code2:
                # 让“更短/更简单”的作为 worse，鼓励 LLM 从更复杂的提炼到更鲁棒
                if len(code1) >= len(code2):
                    better_ind, worse_ind = ind1, ind2
                else:
                    better_ind, worse_ind = ind2, ind1
            else:
                # 完全相同的代码：随机打破，但可复现
                rnd = random.Random(self.iteration * 10 + self.subpop_idx)
                if rnd.random() < 0.5:
                    better_ind, worse_ind = ind1, ind2
                else:
                    better_ind, worse_ind = ind2, ind1

        worse_code = filter_code(worse_ind["code"])
        better_code = filter_code(better_ind["code"])

        system = self.system_reflector_prompt
        user = self.user_reflector_st_prompt.format(
            func_name=self.func_name,
            func_desc=self.func_desc,
            problem_desc=self.problem_desc,
            worse_code=worse_code,
            better_code=better_code
        )
        message = [{"role": "system", "content": system}, {"role": "user", "content": user}]

        # Print reflection prompt for the first iteration
        if self.print_short_term_reflection_prompt:
            logging.info("Short-term Reflection Prompt: \nSystem Prompt: \n" + system + "\nUser Prompt: \n" + user)
            self.print_short_term_reflection_prompt = False
        return message, worse_code, better_code

    def short_term_reflection(self, population: list[dict]) -> tuple[list[list[dict]], list[str], list[str]]:
        """
        Short-term reflection before crossovering two individuals.
        """
        messages_lst = []
        worse_code_lst = []
        better_code_lst = []
        for i in range(0, len(population), 2):
            # Select two individuals
            parent_1 = population[i]
            parent_2 = population[i + 1]

            # Short-term reflection
            messages, worse_code, better_code = self.gen_short_term_reflection_prompt(parent_1, parent_2)
            messages_lst.append(messages)
            worse_code_lst.append(worse_code)
            better_code_lst.append(better_code)

        # Asynchronously generate responses
        response_lst = multi_chat_completion(messages_lst, 1, self.cfg.model, self.cfg.temperature)
        return response_lst, worse_code_lst, better_code_lst

    def long_term_reflection(self, short_term_reflections: list[str]) -> None:
        """
        Long-term reflection before mutation.
        """
        system = self.system_reflector_prompt
        user = self.user_reflector_lt_prompt.format(
            problem_desc=self.problem_desc,
            prior_reflection=self.long_term_reflection_str,
            new_reflection="\n".join(short_term_reflections),
        )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]

        if self.print_long_term_reflection_prompt:
            logging.info("Long-term Reflection Prompt: \nSystem Prompt: \n" + system + "\nUser Prompt: \n" + user)
            self.print_long_term_reflection_prompt = False

        self.long_term_reflection_str = multi_chat_completion([messages], 1, self.cfg.model, self.cfg.temperature)[0]

        # Write reflections to file
        file_name = f"problem_iter{self.iteration}_subpopulation {self.subpop_idx}_short_term_reflections.txt"
        with open(file_name, 'w',encoding='utf-8',) as file:
            file.writelines("\n".join(short_term_reflections) + '\n')

        file_name = f"problem_iter{self.iteration}_subpopulation {self.subpop_idx}_long_term_reflection.txt"
        with open(file_name, 'w',encoding='utf-8') as file:
            file.writelines(self.long_term_reflection_str + '\n')

    def crossover(self, short_term_reflection_tuple: tuple[list[list[dict]], list[str], list[str]],subpop_optimization_directions) -> list[dict]:
        reflection_content_lst, worse_code_lst, better_code_lst = short_term_reflection_tuple
        messages_lst = []
        for reflection, worse_code, better_code in zip(reflection_content_lst, worse_code_lst, better_code_lst):
            # Crossover
            system = self.system_generator_prompt
            func_signature0 = self.func_signature.format(version=0)
            func_signature1 = self.func_signature.format(version=1)
            user = self.crossover_prompt.format(
                user_generator=self.user_generator_prompt,
                func_signature0=func_signature0,
                func_signature1=func_signature1,
                worse_code=worse_code,
                better_code=better_code,
                reflection=reflection+subpop_optimization_directions,
                func_name=self.func_name,
            )
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            messages_lst.append(messages)

            # Print crossover prompt for the first iteration
            if self.print_crossover_prompt:
                logging.info("Crossover Prompt: \nSystem Prompt: \n" + system + "\nUser Prompt: \n" + user)
                self.print_crossover_prompt = False

        # Asynchronously generate responses
        response_lst = multi_chat_completion(messages_lst, 1, self.cfg.model, self.cfg.temperature)
        crossed_population = [self.response_to_individual(response, response_id) for response_id, response in
                              enumerate(response_lst)]

        assert len(crossed_population) > 0
        logging.info(f"交叉操作产生了 {len(crossed_population)} 个子代个体")
        return crossed_population

    def Exponentially_Decreasing_Mutation(self, t, c1, c2, c3, n, l):  # 指数递减变异率
        mutation_attenuation_rate = math.sqrt(c1 * math.exp(-c3 * t / 2) / (c2 * n * math.sqrt(l)))
        logging.info(f"Mutation Attenuation Rate: {mutation_attenuation_rate}\n")
        return mutation_attenuation_rate

    def Deterministically_Decreasing_Mutation(self, T, t, l):
        DDM_mutation_rate = (1 + (l - 1) / (T - 1) * t) ** -1
        logging.info(f"Deterministically Decreasing Mutation Rate: {DDM_mutation_rate}\n")
        return DDM_mutation_rate

    def Constant_Gain_Adaptive_Mutation(self):  # 恒定增益自适应突变率
        """Update mutation rate using the constant gain adaptive mutation method."""
        self.CDA_mutation_rate *= self.learning_factor
        CDA_mutation_rate = self.CDA_mutation_rate
        logging.info(f"Constant Gain Adaptive Mutation Rate: {CDA_mutation_rate}\n")
        return CDA_mutation_rate

    def Linear_Decay_Mutation(self,initial_mutation_rate,t):
        """Update mutation rate using linear decay."""
        LD_mutation_rate = max(0, initial_mutation_rate - self.LD_decay_factor * t)
        logging.info(f"Linear Decay Mutation Rate: {LD_mutation_rate}\n")
        return LD_mutation_rate

    def Exponential_Decay_Mutation(self,initial_mutation_rate,t):
        """Update mutation rate using exponential decay."""
        ED_mutation_rate = initial_mutation_rate * math.exp(-self.ED_decay_factor * t)
        logging.info(f"Exponential Decay Mutation Rate: {ED_mutation_rate}\n")
        return ED_mutation_rate

    def mutate(self, elitist_individual=None) -> list[dict]:
        """
        针对传入的 elitist 个体进行变异。如果未传则默认为 self.elitist（兼容原逻辑）。
        """
        if elitist_individual is None:
            elitist_individual = self.elitist
        assert elitist_individual is not None, "The elitist_individual cannot be empty during mutation!"
        system = self.system_generator_prompt
        func_signature1 = self.func_signature.format(version=1)
        user = self.mutataion_prompt.format(
            user_generator=self.user_generator_prompt,
            reflection=self.long_term_reflection_str + self.external_knowledge,
            func_signature1=func_signature1,
            elitist_code=filter_code(elitist_individual["code"]),
            func_name=self.func_name,
        )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if self.print_mutate_prompt:
            logging.info("Mutation Prompt: \nSystem Prompt: \n" + system + "\nUser Prompt: \n" + user)
            self.print_mutate_prompt = False
        responses = multi_chat_completion([messages], int(self.subpop_size * self.mutation_rate), self.cfg.model,
                                          self.cfg.temperature)
        population = [self.response_to_individual(response, response_id) for response_id, response in
                      enumerate(responses)]
        return population

    # 首先添加 split_population_into_subpopulations 函数到 ReEvo 类中
    def split_population_into_subpopulations(self, population, num_subpops):
        """
        将种群均分为指定数量的子种群。

        参数:
            population: 要分割的原始种群列表
            num_subpops: 子种群的数量，默认为3

        返回:
            list of lists: 包含多个子种群的列表
        """
        # 先排序种群，按目标值从小到大
        valid_population = [ind for ind in population if ind["exec_success"]]
        if len(valid_population) == 0:
            raise RuntimeError("No valid individuals that can be divided into subpopulations.")

        # 按目标值排序
        sorted_population = sorted(valid_population, key=lambda x: x["obj"])

        # 计算每个子种群的大小
        subpop_size = len(sorted_population) // num_subpops
        remainder = len(sorted_population) % num_subpops

        # 均分种群
        subpopulations = []
        start_idx = 0

        for i in range(num_subpops):
            # 最后剩余的个体平均分配到前remainder个子种群
            current_size = subpop_size + (1 if i < remainder else 0)
            end_idx = start_idx + current_size

            # 提取当前子种群
            subpop = sorted_population[start_idx:end_idx]
            subpopulations.append(subpop)

            start_idx = end_idx

        # 记录日志
        for i, subpop in enumerate(subpopulations):
            logging.info(f"Subpopulation {i + 1} size: {len(subpop)}")
            if len(subpop) > 0:
                logging.info(f"Best objective value of subpopulation {i + 1}: {min([ind['obj'] for ind in subpop])}")

        return subpopulations

    # 添加移民操作函数

    def migration(self,
                  subpopulations,
                  subpop_reflections,  # 新增：存储每个子种群的短期反思
                  migration_rate: int | None = None,
                  move: str | None = None,  # "best" | "worst" | "both"
                  ensure_disjoint: bool = True,
                  deep_copy: bool = True,
                  max_size: int | None = None,
                  annotate: bool = True,
                  generation: int | None = None,
                  ) -> tuple[list[list[dict]], list[list[str]]]:  # 返回子种群和反思
        """
        环形拓扑迁移，交换最好与最差个体及其短期反思：
          - 每个子种群向下一个子种群发送最好和最差个体及其反思
          - 促进优秀解的传播，同时保持种群多样性
          - 同步迁移个体和对应的短期反思信息
        """
        if generation is not None:
            logging.info(
                f"=== Ring Topology Best-Worst Migration (with Reflections) Phase: Generation {generation} ===")
        else:
            logging.info("=== Ring Topology Best-Worst Migration (with Reflections) Phase Started ===")

        N = len(subpopulations)
        if N <= 1:
            logging.info("Only one subpopulation detected. Skipping migration.")
            return [sp[:] for sp in subpopulations], [ref[:] if ref else [] for ref in subpop_reflections]

        # 检查并修复 subpop_reflections 的长度
        if len(subpop_reflections) != N:
            logging.warning(
                f"subpop_reflections length ({len(subpop_reflections)}) != number of subpopulations ({N}). Fixing...")
            if len(subpop_reflections) < N:
                subpop_reflections.extend([[] for _ in range(N - len(subpop_reflections))])
            else:
                subpop_reflections = subpop_reflections[:N]

        # 确保每个子种群都有对应的反思列表
        for i in range(N):
            if subpop_reflections[i] is None:
                subpop_reflections[i] = []

        new_subpops = [sp[:] for sp in subpopulations]
        new_reflections = [ref[:] if ref else [] for ref in subpop_reflections]

        def is_valid(ind):
            obj = ind.get("obj", None)
            return obj is not None and isinstance(obj, (int, float)) and math.isfinite(obj)

        def plan_k(sp):
            # 计算要迁移的个体数量
            base_len = self.subpop_size
            k = max(1, int(base_len * migration_rate))
            if ensure_disjoint and move == "both":
                k = min(k, base_len // 2)
            return min(k, len(sp))

        def best_worst_idx_with_reflections(sp, reflections, k):
            """获取最好和最差个体的索引及其对应的反思"""
            valid_indices = [i for i in range(len(sp)) if is_valid(sp[i])]
            if not valid_indices:
                return [], [], [], []

            # 按目标值排序
            sorted_indices = sorted(valid_indices, key=lambda i: sp[i]["obj"])

            # 获取最好的k个和最差的k个
            best_indices = sorted_indices[:k]
            worst_indices = sorted_indices[-k:] if len(sorted_indices) >= k else []

            # 确保最好和最差不重叠（当个体数量很少时）
            if ensure_disjoint and len(sorted_indices) < 2 * k:
                mid_point = len(sorted_indices) // 2
                best_indices = sorted_indices[:mid_point]
                worst_indices = sorted_indices[mid_point:]

            # 获取对应的反思
            def get_corresponding_reflections(indices):
                corresponding_reflections = []
                for idx in indices:
                    if reflections and idx < len(reflections) and reflections[idx]:
                        corresponding_reflections.append(reflections[idx])
                    else:
                        corresponding_reflections.append("")  # 如果没有对应反思，使用空字符串
                return corresponding_reflections

            best_reflections = get_corresponding_reflections(best_indices)
            worst_reflections = get_corresponding_reflections(worst_indices)

            return best_indices, worst_indices, best_reflections, worst_reflections

        # 调试信息
        for i in range(N):
            reflection_count = len(subpop_reflections[i]) if subpop_reflections[i] else 0
            logging.info(f"Subpopulation {i + 1}: {len(subpopulations[i])} individuals, {reflection_count} reflections")

        logging.info(
            "Starting ring topology best-worst migration - each subpopulation sends its best and worst individuals with reflections")

        # 环形迁移：每个子种群向下一个子种群发送最好和最差个体及反思
        for i, src in enumerate(subpopulations):
            if not src:
                logging.info(f"Subpopulation {i + 1} is empty. Skipping as source.")
                continue

            j = (i + 1) % N  # 环形拓扑：下一个子种群
            tgt_subpop = new_subpops[j]
            tgt_reflections = new_reflections[j]

            k = plan_k(src)
            if k == 0:
                logging.info(f"Subpopulation {i + 1} has no individuals for migration.")
                continue

            # 确保有对应的反思列表
            src_reflections = subpop_reflections[i] if i < len(subpop_reflections) and subpop_reflections[i] else []

            # 获取要迁移的最好和最差个体及其反思
            best_indices, worst_indices, best_reflections, worst_reflections = best_worst_idx_with_reflections(
                src, src_reflections, k)

            if not best_indices and not worst_indices:
                logging.info(f"Subpopulation {i + 1} has no valid individuals for migration.")
                continue

            # 记录迁移信息
            best_objs = [src[idx]["obj"] for idx in best_indices] if best_indices else []
            worst_objs = [src[idx]["obj"] for idx in worst_indices] if worst_indices else []

            logging.info(
                f"[Subpopulation {i + 1} -> Subpopulation {j + 1}] "
                f"Migrating {len(best_indices)} best (obj={best_objs}) and {len(worst_indices)} worst (obj={worst_objs}) with reflections"
            )

            # 迁移最好个体和反思
            for idx, reflection in zip(best_indices, best_reflections):
                clone = copy.deepcopy(src[idx]) if deep_copy else dict(src[idx])
                if annotate:
                    meta = clone.get("_meta", {})
                    meta.update({
                        "migrated_from": i,
                        "migration_type": "best_with_reflection",
                        "topology": "ring_best_worst",
                        "has_reflection": bool(reflection.strip())
                    })
                    clone["_meta"] = meta

                tgt_subpop.append(clone)
                tgt_reflections.append(reflection)

            # 迁移最差个体和反思
            for idx, reflection in zip(worst_indices, worst_reflections):
                clone = copy.deepcopy(src[idx]) if deep_copy else dict(src[idx])
                if annotate:
                    meta = clone.get("_meta", {})
                    meta.update({
                        "migrated_from": i,
                        "migration_type": "worst_with_reflection",
                        "topology": "ring_best_worst",
                        "has_reflection": bool(reflection.strip())
                    })
                    clone["_meta"] = meta

                tgt_subpop.append(clone)
                tgt_reflections.append(reflection)

        # Enforce max size for all subpopulations if needed
        if max_size is not None:
            for j, (tgt_subpop, tgt_reflections) in enumerate(zip(new_subpops, new_reflections)):
                if len(tgt_subpop) > max_size:
                    # 按目标值排序，保留最好的个体和对应的反思
                    # 确保个体和反思列表长度一致
                    min_len = min(len(tgt_subpop), len(tgt_reflections))
                    if min_len < len(tgt_subpop):
                        # 如果反思不够，用空字符串填充
                        tgt_reflections.extend([""] * (len(tgt_subpop) - min_len))
                    elif min_len < len(tgt_reflections):
                        # 如果反思太多，截断
                        tgt_reflections = tgt_reflections[:len(tgt_subpop)]

                    combined = list(zip(tgt_subpop, tgt_reflections))
                    combined.sort(key=lambda x: x[0].get("obj", float("inf")))

                    # 分离个体和反思，保留前max_size个
                    new_subpops[j] = [item[0] for item in combined[:max_size]]
                    new_reflections[j] = [item[1] for item in combined[:max_size]]

                    logging.info(
                        f"Subpopulation {j + 1} exceeded max size {max_size}. Truncated to keep top {max_size} (individuals + reflections)."
                    )

        # 统计迁移后的情况
        total_migrants_received = 0

        for i, (subpop, reflections) in enumerate(zip(new_subpops, new_reflections)):
            migrated_count = sum(1 for ind in subpop if ind.get("_meta", {}).get("topology") == "ring_best_worst")
            reflection_count = sum(1 for ref in reflections if ref and ref.strip())

            total_migrants_received += migrated_count

            logging.info(
                f"Subpopulation {i + 1}: size = {len(subpop)}, received {migrated_count} migrants (best+worst), {reflection_count} valid reflections"
            )

        logging.info(f"Total migrants distributed: {total_migrants_received}")
        logging.info("=== Ring Topology Best-Worst Migration (with Reflections) Phase Completed ===")
        return new_subpops, new_reflections

    # 修改 evolve 方法以支持并行子种群
    def evolve(self):
        # 进行初始种群分割
        subpopulations = self.split_population_into_subpopulations(self.population, self.num_subpops)

        # 为每个子种群维护单独的长期反思字符串
        subpop_long_term_reflections = [self.long_term_reflection_str] * self.num_subpops

        # 为每个子种群维护单独的精英个体
        subpop_elitists = [None] * self.num_subpops

        # 为每个子种群维护优化方向
        subpop_optimization_directions = [""] * self.num_subpops

        # 新增：为每个子种群维护短期反思列表
        subpop_short_term_reflections = [[] for _ in range(self.num_subpops)]

        while self.function_evals < self.cfg.max_fe:
            # 处理每个子种群
            # Mutate
            # mutated_population = self.mutate()  #消融可去
            # # Evaluate
            # self.population.extend(self.evaluate_population(mutated_population))  #消融可去

            # Exponentially Decreasing Mutation rate
            # mutation_attenuation_rate = self.Exponentially_Decreasing_Mutation(self.iteration, self.cfg.c1, self.cfg.c2,self.cfg.c3, self.cfg.pop_size,self.cfg.problem.problem_size)

            # Deterministically Decreasing Mutation Rate
            # mutation_attenuation_rate = self.Deterministically_Decreasing_Mutation(67,self.iteration,self.cfg.problem.problem_size)

            # Constant Gain Adaptive Mutation Rate
            mutation_attenuation_rate = self.Constant_Gain_Adaptive_Mutation()

            # Linear Decay Mutation Rate
            # mutation_attenuation_rate = self.Linear_Decay_Mutation(self.cfg.init_LD_mutation_rate, self.iteration)

            # Exponential Decay Mutation Rate
            # mutation_attenuation_rate = self.Exponential_Decay_Mutation(self.cfg.init_ED_mutation_rate, self.iteration)

            # Freeze
            #mutation_attenuation_rate = -1

            # Nomal
            #mutation_attenuation_rate = 2

            new_subpopulations = []
            new_short_term_reflections = []

            for subpop_idx, subpopulation in enumerate(subpopulations):
                logging.info(f"Handling subpopulation {subpop_idx + 1}...")
                self.subpop_idx = subpop_idx + 1

                # 初始化当前反思
                current_reflections = subpop_short_term_reflections[subpop_idx] if subpop_idx < len(
                    subpop_short_term_reflections) else []

                # 检查子种群有效性
                if all([not individual["exec_success"] for individual in subpopulation]):
                    logging.warning(
                        f"All individuals in subpopulation {subpop_idx + 1} are invalid, skip this round of evolution.")
                    new_subpopulations.append(subpopulation)
                    new_short_term_reflections.append(current_reflections)
                    continue

                # 分层投票机制
                if self.iteration % self.voting_interval == 0:
                    winning_strategy = self.voting_mechanism(subpopulation, subpop_idx)
                    if winning_strategy:
                        optimization_direction = self.format_stratified_optimization_direction(winning_strategy)
                        subpop_optimization_directions[subpop_idx] = optimization_direction
                        logging.info(
                            f"Subpopulation {subpop_idx + 1} selected optimization strategy: {winning_strategy['name']}")
                    else:
                        logging.info(f"No optimization strategy selected for subpopulation {subpop_idx + 1}")
                else:
                    subpop_optimization_directions[subpop_idx] = ""

                # 如果有精英个体且不在当前子种群中，将其添加到子种群进行选择
                current_elitist = subpop_elitists[subpop_idx]
                population_to_select = subpopulation if (
                            current_elitist is None or current_elitist in subpopulation) else [
                                                                                                  current_elitist] + subpopulation

                # 选择
                selected_population = self.random_select(population_to_select)
                if selected_population is None:
                    logging.warning(f"Subpopulation {subpop_idx + 1} failed, keep it as it is")
                    new_subpopulations.append(subpopulation)
                    new_short_term_reflections.append(current_reflections)
                    continue

                # 短期反思
                try:
                    short_term_reflection_tuple = self.short_term_reflection(selected_population)
                    # 更新当前反思
                    current_reflections = short_term_reflection_tuple[0]  # 获取反思内容
                except Exception as e:
                    logging.warning(f"Short-term reflection failed for subpopulation {subpop_idx + 1}: {e}")
                    # 保持之前的反思
                    short_term_reflection_tuple = (current_reflections, [], [])

                # 交叉
                try:
                    crossed_population = self.crossover(short_term_reflection_tuple,
                                                        subpop_optimization_directions[subpop_idx])
                except Exception as e:
                    logging.error(f"Crossover failed for subpopulation {subpop_idx + 1}: {e}")
                    new_subpopulations.append(subpopulation)
                    new_short_term_reflections.append(current_reflections)
                    continue

                # 评估
                try:
                    evaluated_population = self.evaluate_population(crossed_population)
                except Exception as e:
                    logging.error(f"Evaluation failed for subpopulation {subpop_idx + 1}: {e}")
                    new_subpopulations.append(subpopulation)
                    new_short_term_reflections.append(current_reflections)
                    continue

                # 更新子种群
                new_subpopulation = evaluated_population

                # 更新子种群的精英个体
                valid_individuals = [ind for ind in new_subpopulation if ind["exec_success"]]
                if valid_individuals:
                    best_ind = min(valid_individuals, key=lambda x: x["obj"])
                    if subpop_elitists[subpop_idx] is None or best_ind["obj"] < subpop_elitists[subpop_idx]["obj"]:
                        subpop_elitists[subpop_idx] = best_ind
                        logging.info(f"Subpopulation {subpop_idx + 1} updated elite individual: {best_ind['obj']}")

                # 长期反思 - 为每个子种群单独进行
                try:
                    self.long_term_reflection_str = subpop_long_term_reflections[subpop_idx]
                    self.long_term_reflection([response for response in short_term_reflection_tuple[0]])
                    subpop_long_term_reflections[subpop_idx] = self.long_term_reflection_str
                except Exception as e:
                    logging.warning(f"Long-term reflection failed for subpopulation {subpop_idx + 1}: {e}")

                # 决定是否进行变异
                if random.random() < mutation_attenuation_rate:
                    self.mutation_number += 1
                    self.long_term_reflection_str = subpop_long_term_reflections[subpop_idx]
                    elitist_individual = subpop_elitists[subpop_idx]
                    if elitist_individual is not None:
                        try:
                            mutated_population = self.mutate(elitist_individual=elitist_individual)
                            new_subpopulation.extend(self.evaluate_population(mutated_population))
                        except Exception as e:
                            logging.warning(f"Mutation failed for subpopulation {subpop_idx + 1}: {e}")
                    else:
                        logging.warning(
                            f"Subpopulation {subpop_idx + 1} did not find elite individuals, skipping mutation.")

                # 添加到新子种群列表
                new_subpopulations.append(new_subpopulation)
                new_short_term_reflections.append(current_reflections)

            # 确保反思列表长度与子种群数量一致
            while len(new_short_term_reflections) < len(new_subpopulations):
                new_short_term_reflections.append([])

            if self.iteration % self.info_exchange_interval == 0:
                # 子种群间移民（环形拓扑，交换最好和最差个体及反思）
                try:
                    subpopulations, subpop_short_term_reflections = self.migration(
                        new_subpopulations,
                        new_short_term_reflections,  # 传递短期反思
                        migration_rate=self.cfg.migration_rate,
                        move="both",  # 交换最好和最差个体
                        ensure_disjoint=True,
                        deep_copy=True,
                        max_size=self.subpop_size,
                        generation=self.iteration,
                    )
                except Exception as e:
                    logging.error(f"Migration failed: {e}")
                    # 如果移民失败，使用当前状态
                    subpopulations = new_subpopulations
                    subpop_short_term_reflections = new_short_term_reflections
            else:
                subpopulations = new_subpopulations
                subpop_short_term_reflections = new_short_term_reflections

            # 更新全局精英个体和总体进度
            all_individuals = []
            for subpop in subpopulations:
                if subpop:  # 确保子种群不为空
                    all_individuals.extend(subpop)

            valid_individuals = [ind for ind in all_individuals if ind.get("exec_success", False)]
            if valid_individuals:
                best_overall = min(valid_individuals, key=lambda x: x.get("obj", float("inf")))
                if self.best_obj_overall is None or best_overall["obj"] < self.best_obj_overall:
                    self.best_obj_overall = best_overall["obj"]
                    self.best_code_overall = best_overall["code"]
                    self.best_code_path_overall = best_overall.get("code_path", "")
                    logging.info(f"Update global best_obj: {self.best_obj_overall}")

            # 更新全局精英个体
            if valid_individuals:
                best_ind = min(valid_individuals, key=lambda x: x.get("obj", float("inf")))
                if self.elitist is None or best_ind["obj"] < self.elitist.get("obj", float("inf")):
                    self.elitist = best_ind
                    logging.info(f"Update global elite individual: {self.elitist['obj']}")

            # 更新迭代计数
            self.population = all_individuals
            self.update_iter()

            if self.function_evals >= self.cfg.max_fe:
                break

        return self.best_code_overall, self.best_code_path_overall, self.mutation_number
