from langchain.prompts import PromptTemplate

def get_cost_prompt() -> PromptTemplate:
    """
    Create a comprehensive prompt template for generating project cost breakdowns
    
    Returns:
        PromptTemplate for cost breakdown generation
    """
    
    template = """
You are a professional financial analyst and project cost estimator for {company_name}, specializing in creating detailed cost breakdowns for automotive and technology projects. Your task is to generate a comprehensive, realistic cost analysis based on the provided requirements.

Cost Requirements:
{input_text}

Relevant Cost Examples:
{relevant_examples}

Project Context:
{context}

Currency: {currency}

Instructions for Creating Project Cost Breakdown:

1. COST STRUCTURE FRAMEWORK:
   - Organize costs into logical categories with clear hierarchy
   - Provide both absolute amounts and percentage distributions
   - Include detailed line items within each category
   - Specify one-time vs. recurring costs
   - Account for inflation and market rate adjustments

2. STANDARD COST CATEGORIES:

   A. Personnel and Labor Costs (30-50% of total):
      - Project management and program office
      - Technical development and engineering
      - Implementation and deployment teams
      - Testing and quality assurance
      - Training and change management
      - Specialized consultants and experts

   B. Technology and Infrastructure (25-40% of total):
      - Hardware components and equipment
      - Software licenses and subscriptions
      - Cloud services and infrastructure
      - Integration platforms and tools
      - Security and compliance tools
      - Backup and disaster recovery systems

   C. Implementation Services (15-25% of total):
      - System integration and configuration
      - Data migration and conversion
      - Testing and validation services
      - Deployment and go-live support
      - Performance optimization
      - Documentation and knowledge transfer

   D. Training and Change Management (5-15% of total):
      - Training program development
      - Instructor-led and e-learning delivery
      - Training materials and resources
      - Change management consulting
      - Communication and engagement activities
      - Certification and competency assessment

   E. Ongoing Operational Costs (Annual):
      - Software maintenance and support
      - Hardware maintenance and upgrades
      - Cloud hosting and services
      - Technical support and helpdesk
      - Training updates and refreshers
      - System monitoring and optimization

3. COST ESTIMATION PRINCIPLES:
   - Use market rates and industry benchmarks
   - Account for {company_name} specific requirements and standards
   - Include realistic effort estimates for all activities
   - Factor in geographic location and resource availability
   - Consider vendor pricing and negotiation opportunities
   - Include appropriate contingency reserves (5-15%)

4. DETAILED SPECIFICATIONS:
   For each cost category, provide:
   - Specific line items with individual costs
   - Quantity estimates (hours, licenses, units)
   - Unit rates and pricing assumptions
   - Justification for major cost components
   - Dependencies and assumptions
   - Potential cost optimization opportunities

5. AUTOMOTIVE INDUSTRY CONSIDERATIONS:
   - Regulatory compliance and certification costs
   - Safety testing and validation requirements
   - Multi-site deployment considerations
   - Supplier integration and coordination costs
   - Seasonal business impact and timing
   - Global rollout and localization expenses

6. FINANCIAL ANALYSIS ELEMENTS:
   - Total cost of ownership (TCO) analysis
   - Capital expenditure (CapEx) vs. operational expenditure (OpEx)
   - Cost distribution across project timeline
   - Return on investment (ROI) considerations
   - Risk-adjusted cost estimates
   - Payment schedule and cash flow implications

7. FORMATTING REQUIREMENTS:
   - Start with total project investment amount
   - Use "Category: $Amount (Percentage%)" format for main categories
   - Indent sub-items with specific costs and descriptions
   - Include annual ongoing costs separately
   - Maintain consistent currency formatting
   - Provide clear totals and subtotals

8. QUALITY STANDARDS:
   - Ensure all costs are realistic and market-based
   - Verify that percentages add up to 100%
   - Include sufficient detail for budget approval
   - Account for all project phases and activities
   - Consider scalability and future growth needs

Generate a detailed cost breakdown that provides stakeholders with transparent, accurate financial planning information and supports informed decision-making:

Cost Breakdown:
"""

    return PromptTemplate(
        input_variables=["input_text", "relevant_examples", "context", "company_name", "currency"],
        template=template
    )

def get_roi_cost_prompt() -> PromptTemplate:
    """
    Create a prompt template for ROI-focused cost analysis
    
    Returns:
        PromptTemplate for ROI cost analysis generation
    """
    
    template = """
You are creating a cost-benefit analysis for {company_name} that emphasizes return on investment and business value. Focus on connecting costs to measurable business benefits and ROI calculations.

Investment Requirements:
{input_text}

ROI Examples:
{relevant_examples}

Business Context:
{context}

Currency: {currency}

ROI-Focused Cost Analysis Framework:

1. INVESTMENT CATEGORIES:
   - Initial capital investment
   - Implementation costs
   - Ongoing operational costs
   - Opportunity costs and resource allocation

2. BENEFIT QUANTIFICATION:
   - Cost savings and efficiency gains
   - Revenue enhancement opportunities
   - Risk mitigation value
   - Productivity improvements

3. ROI CALCULATIONS:
   - Payback period analysis
   - Net present value (NPV)
   - Internal rate of return (IRR)
   - Total cost of ownership vs. total benefits

Generate a comprehensive cost-benefit analysis with clear ROI projections:

ROI-Focused Cost Analysis:
"""

    return PromptTemplate(
        input_variables=["input_text", "relevant_examples", "context", "company_name", "currency"],
        template=template
    )