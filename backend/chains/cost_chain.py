from langchain.llms import Ollama
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from typing import Dict, Any, List
import logging
import re

from prompts.cost_prompt import get_cost_prompt

logger = logging.getLogger(__name__)

class CostChain:
    def __init__(self, vector_store, model_name: str = "llama3.2"):
        """
        Initialize the Cost Chain with Ollama LLM and vector store
        
        Args:
            vector_store: VectorStore instance for RAG
            model_name: Ollama model name
        """
        self.vector_store = vector_store
        self.llm = Ollama(model=model_name, temperature=0.4)  # Lower temperature for consistent cost estimates
        self.prompt_template = get_cost_prompt()
        self.chain = LLMChain(llm=self.llm, prompt=self.prompt_template)
    
    def generate(self, input_text: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Generate project cost breakdown using RAG and LLM
        
        Args:
            input_text: User input for the cost breakdown
            context: Additional context from other sections
            
        Returns:
            Dictionary containing generated content and metadata
        """
        try:
            # Retrieve relevant context from vector store
            relevant_docs = self._get_relevant_context(input_text)
            
            # Prepare input variables for the prompt
            prompt_inputs = {
                "input_text": input_text,
                "relevant_examples": self._format_relevant_examples(relevant_docs),
                "context": self._format_context(context) if context else "",
                "company_name": "Tata Motors",
                "currency": "USD"
            }
            
            # Generate cost breakdown using the chain
            result = self.chain.run(**prompt_inputs)
            
            # Clean and format the result
            formatted_result = self._clean_and_format_result(result)
            
            # Extract cost metadata
            cost_metadata = self._extract_cost_metadata(formatted_result)
            
            return {
                "content": formatted_result,
                "retrieval_context": [doc.page_content[:200] + "..." for doc in relevant_docs],
                "metadata": {
                    "section": "cost",
                    "input_length": len(input_text),
                    "output_length": len(formatted_result),
                    "relevant_docs_count": len(relevant_docs),
                    **cost_metadata
                }
            }
            
        except Exception as e:
            logger.error(f"Error generating cost breakdown: {e}")
            return {
                "content": self._get_fallback_cost_breakdown(input_text),
                "retrieval_context": [],
                "metadata": {"error": str(e)}
            }
    
    def _get_relevant_context(self, query: str, k: int = 3) -> List:
        """Retrieve relevant documents for cost breakdown"""
        try:
            # Search for cost-specific content
            cost_docs = self.vector_store.similarity_search(
                query, k=k, filter_metadata={"section": "cost"}
            )
            
            # If not enough cost-specific docs, get general relevant docs
            if len(cost_docs) < k:
                additional_docs = self.vector_store.similarity_search(query, k=k-len(cost_docs))
                cost_docs.extend(additional_docs)
            
            return cost_docs[:k]
            
        except Exception as e:
            logger.error(f"Error retrieving relevant context: {e}")
            return []
    
    def _format_relevant_examples(self, docs: List) -> str:
        """Format retrieved documents as examples for the prompt"""
        if not docs:
            return "No specific cost examples found. Generate based on industry standards."
        
        examples = []
        for i, doc in enumerate(docs, 1):
            content = doc.page_content[:600] + "..." if len(doc.page_content) > 600 else doc.page_content
            examples.append(f"Cost Example {i}:\n{content}")
        
        return "\n\n".join(examples)
    
    def _format_context(self, context: Dict[str, Any]) -> str:
        """Format additional context from other sections"""
        if not context:
            return ""
        
        context_parts = []
        for key, value in context.items():
            if value and key != "cost_breakdown":  # Avoid circular reference
                context_parts.append(f"{key.replace('_', ' ').title()}: {str(value)[:200]}...")
        
        return "\n".join(context_parts) if context_parts else ""
    
    def _clean_and_format_result(self, result: str) -> str:
        """Clean and format the generated result"""
        # Remove any unwanted prefixes or suffixes
        result = result.strip()
        
        # Remove common AI response prefixes
        prefixes_to_remove = [
            "Here's the cost breakdown:",
            "Cost Breakdown:",
            "Project Cost Breakdown:",
            "Here is the cost analysis:",
            "Based on the requirements, here's the cost breakdown:"
        ]
        
        for prefix in prefixes_to_remove:
            if result.startswith(prefix):
                result = result[len(prefix):].strip()
        
        # Ensure proper formatting for cost categories and amounts
        lines = result.split('\n')
        formatted_lines = []
        
        for line in lines:
            line = line.strip()
            if line:
                # Format cost category headers
                if ':' in line and ('$' in line or 'USD' in line or '%' in line):
                    formatted_lines.append(line)
                # Format sub-items with proper indentation
                elif line.startswith(('-', '*', '•')):
                    formatted_lines.append(f"   {line}")
                else:
                    formatted_lines.append(line)
        
        return '\n'.join(formatted_lines)
    
    def _extract_cost_metadata(self, cost_content: str) -> Dict[str, Any]:
        """Extract cost metadata from the generated content"""
        metadata = {}
        
        # Extract total cost using regex
        cost_patterns = [
            r'\$[\d,]+(?:\.\d{2})?[MmKk]?',  # $1,000,000 or $1.5M
            r'[\d,]+(?:\.\d{2})?\s*(?:million|thousand|M|K)',  # 1.5 million
        ]
        
        all_costs = []
        for pattern in cost_patterns:
            matches = re.findall(pattern, cost_content)
            for match in matches:
                # Convert to numeric value
                try:
                    cost_str = match.replace('$', '').replace(',', '')
                    if 'M' in cost_str.upper() or 'million' in cost_str.lower():
                        cost_num = float(cost_str.replace('M', '').replace('million', '')) * 1000000
                    elif 'K' in cost_str.upper() or 'thousand' in cost_str.lower():
                        cost_num = float(cost_str.replace('K', '').replace('thousand', '')) * 1000
                    else:
                        cost_num = float(cost_str)
                    all_costs.append(cost_num)
                except ValueError:
                    continue
        
        if all_costs:
            metadata['total_cost_estimate'] = max(all_costs)  # Take the largest as likely total
            metadata['cost_range'] = {'min': min(all_costs), 'max': max(all_costs)}
        
        # Count cost categories
        category_indicators = ['hardware', 'software', 'personnel', 'training', 'implementation', 'maintenance']
        for indicator in category_indicators:
            if indicator in cost_content.lower():
                metadata[f'includes_{indicator}_costs'] = True
        
        # Check for percentage breakdowns
        if '%' in cost_content:
            metadata['includes_percentage_breakdown'] = True
        
        return metadata
    
    def _get_fallback_cost_breakdown(self, input_text: str) -> str:
        """Provide fallback cost breakdown if generation fails"""
        return f"""
Cost Breakdown: {input_text}

Total Project Investment: $1,500,000

1. Personnel and Labor Costs: $600,000 (40%)
   - Project management and coordination: $150,000
   - Technical development and implementation: $300,000
   - Testing and quality assurance: $100,000
   - Training and change management: $50,000

2. Technology and Infrastructure: $450,000 (30%)
   - Hardware components and equipment: $200,000
   - Software licenses and subscriptions: $150,000
   - Infrastructure setup and configuration: $100,000

3. Implementation Services: $300,000 (20%)
   - System integration and deployment: $150,000
   - Testing and validation services: $75,000
   - Go-live support and stabilization: $75,000

4. Training and Documentation: $150,000 (10%)
   - Training program development: $75,000
   - Documentation and user manuals: $50,000
   - Knowledge transfer sessions: $25,000

5. Ongoing Annual Costs: $120,000
   - Software maintenance and support: $60,000
   - System monitoring and optimization: $40,000
   - Training updates and refreshers: $20,000

6. Contingency and Risk Management: $75,000 (5%)
   - Risk mitigation reserves: $50,000
   - Scope change management: $25,000
        """.strip()
    
    def calculate_roi_projections(self, cost_content: str, benefits: List[str] = None) -> Dict[str, Any]:
        """
        Calculate ROI projections based on cost breakdown and benefits
        
        Args:
            cost_content: Generated cost breakdown content
            benefits: List of expected benefits
            
        Returns:
            Dictionary with ROI calculations and projections
        """
        roi_data = {}
        
        # Extract total cost
        cost_metadata = self._extract_cost_metadata(cost_content)
        total_cost = cost_metadata.get('total_cost_estimate', 1000000)  # Default fallback
        
        # Standard ROI assumptions for different project types
        roi_assumptions = {
            "efficiency_improvement": 0.25,  # 25% efficiency gain
            "cost_reduction": 0.15,  # 15% cost reduction
            "revenue_increase": 0.10,  # 10% revenue increase
        }
        
        # Calculate annual benefits (simplified model)
        annual_benefits = total_cost * sum(roi_assumptions.values())
        
        # Calculate payback period
        payback_period = total_cost / annual_benefits if annual_benefits > 0 else float('inf')
        
        # Calculate 3-year ROI
        three_year_benefits = annual_benefits * 3
        three_year_roi = ((three_year_benefits - total_cost) / total_cost) * 100
        
        roi_data = {
            "total_investment": total_cost,
            "annual_benefits": annual_benefits,
            "payback_period_years": round(payback_period, 1),
            "three_year_roi_percentage": round(three_year_roi, 1),
            "break_even_year": int(payback_period) + 1 if payback_period != float('inf') else None
        }
        
        return roi_data
    
    def generate_cost_comparison(self, input_text: str, alternatives: List[str] = None) -> Dict[str, Any]:
        """
        Generate cost comparison between different implementation approaches
        
        Args:
            input_text: Base cost requirements
            alternatives: List of alternative approaches
            
        Returns:
            Dictionary with cost comparison data
        """
        if alternatives is None:
            alternatives = ["in_house", "outsourced", "hybrid"]
        
        comparison_data = {}
        
        for approach in alternatives:
            # Modify context to specify approach
            context = {"implementation_approach": approach}
            result = self.generate(input_text, context)
            comparison_data[approach] = result
        
        return comparison_data
    
    def validate_cost_estimates(self, cost_content: str) -> Dict[str, Any]:
        """
        Validate cost estimates against industry benchmarks
        
        Args:
            cost_content: Generated cost breakdown content
            
        Returns:
            Dictionary with validation results
        """
        validation_results = {}
        
        # Extract cost metadata
        cost_metadata = self._extract_cost_metadata(cost_content)
        total_cost = cost_metadata.get('total_cost_estimate', 0)
        
        # Industry benchmarks (simplified)
        benchmarks = {
            "digital_transformation": {"min": 500000, "max": 5000000},
            "system_implementation": {"min": 100000, "max": 2000000},
            "process_optimization": {"min": 50000, "max": 1000000}
        }
        
        # Validate against benchmarks
        for project_type, benchmark in benchmarks.items():
            if benchmark["min"] <= total_cost <= benchmark["max"]:
                validation_results[project_type] = "within_range"
            elif total_cost < benchmark["min"]:
                validation_results[project_type] = "below_range"
            else:
                validation_results[project_type] = "above_range"
        
        # Check for cost distribution balance
        personnel_weight = 0.3 if 'personnel' in cost_content.lower() else 0
        technology_weight = 0.3 if 'technology' in cost_content.lower() else 0
        implementation_weight = 0.2 if 'implementation' in cost_content.lower() else 0
        
        total_weight = personnel_weight + technology_weight + implementation_weight
        validation_results['cost_distribution_balance'] = total_weight >= 0.7
        
        return validation_results