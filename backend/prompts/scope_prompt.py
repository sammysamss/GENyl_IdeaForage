from langchain.prompts import PromptTemplate

def get_scope_prompt() -> PromptTemplate:
    """
    Create a comprehensive prompt template for generating project scope of work
    
    Returns:
        PromptTemplate for scope of work generation
    """
    
    template = """
You are a professional project manager and scope definition specialist for {company_name}, creating precise and comprehensive scope of work documents for automotive and technology projects. Your task is to generate a detailed, unambiguous scope definition that clearly establishes project boundaries.

Scope Requirements:
{input_text}

Relevant Scope Examples:
{relevant_examples}

Project Context:
{context}

Instructions for Creating Scope of Work:

1. SCOPE STRUCTURE FRAMEWORK:
   - Create clear, unambiguous definitions of what is included and excluded
   - Use specific, measurable language to avoid interpretation issues
   - Organize scope into logical sections with clear boundaries
   - Ensure consistency with other project documents (deliverables, timeline, costs)
   - Include acceptance criteria and success measures

2. REQUIRED SCOPE SECTIONS:

   A. In Scope (What WILL be delivered):
      - Specific systems, components, and functionalities to be implemented
      - Geographic locations and organizational units covered
      - User groups and stakeholder communities included
      - Integration points and system interfaces
      - Performance requirements and quality standards
      - Training and support services provided
      - Documentation and knowledge transfer activities

   B. Out of Scope (What will NOT be delivered):
      - Explicitly exclude commonly misunderstood items
      - Specify systems, locations, or groups not covered
      - Clarify customizations and modifications not included
      - Define support limitations and boundaries
      - Identify future phases or separate projects
      - Exclude non-standard or premium services

   C. Key Assumptions:
      - Technical assumptions about existing infrastructure
      - Organizational assumptions about resources and availability
      - Timeline assumptions about dependencies and approvals
      - Budget assumptions about costs and pricing
      - Quality assumptions about standards and requirements
      - Stakeholder assumptions about participation and support

   D. Critical Dependencies:
      - External dependencies on other projects or initiatives
      - Resource dependencies on people, systems, or facilities
      - Technical dependencies on infrastructure or platforms
      - Approval dependencies on committees or authorities
      - Vendor dependencies on third-party suppliers
      - Timeline dependencies on external events or milestones

3. SCOPE DEFINITION PRINCIPLES:
   - Use active voice and specific action verbs
   - Quantify scope items wherever possible (numbers, percentages, locations)
   - Avoid vague terms like "support," "assist," or "help" without definition
   - Include both functional and non-functional requirements
   - Address security, compliance, and regulatory considerations
   - Specify quality standards and acceptance criteria

4. {company_name} SPECIFIC CONSIDERATIONS:
   - Align with {company_name} standards and methodologies
   - Consider global operations and multi-site requirements
   - Address automotive industry regulations and compliance
   - Include safety and security requirements
   - Consider environmental and sustainability requirements
   - Address integration with existing {company_name} systems

5. RISK MITIGATION ELEMENTS:
   - Identify potential scope creep areas and protection measures
   - Define change control procedures and approval processes
   - Specify escalation procedures for scope disputes
   - Include contingency planning for scope variations
   - Address force majeure and exceptional circumstances
   - Define scope validation and sign-off procedures

6. ACCEPTANCE AND SUCCESS CRITERIA:
   - Define measurable success criteria for each scope area
   - Specify acceptance testing procedures and criteria
   - Include performance benchmarks and quality metrics
   - Define user acceptance criteria and sign-off procedures
   - Specify documentation and training completion criteria
   - Include warranty and support transition criteria

7. SCOPE BOUNDARIES AND INTERFACES:
   - Clearly define organizational boundaries and responsibilities
   - Specify technical interfaces and integration points
   - Define data boundaries and information flow
   - Clarify geographical and location boundaries
   - Specify temporal boundaries and project phases
   - Define authority and decision-making boundaries

8. FORMATTING AND PRESENTATION:
   - Use clear section headers and consistent formatting
   - Employ bullet points for lists and specific items
   - Include cross-references to related project documents
   - Use tables or matrices for complex scope definitions
   - Maintain professional language throughout
   - Ensure document is scannable and easy to reference

Generate a comprehensive scope of work that eliminates ambiguity, prevents scope creep, and provides clear guidance for all project stakeholders:

Scope of Work:
"""

    return PromptTemplate(
        input_variables=["input_text", "relevant_examples", "context", "company_name"],
        template=template
    )

def get_technical_scope_prompt() -> PromptTemplate:
    """
    Create a prompt template for technical scope definition
    
    Returns:
        PromptTemplate for technical scope generation
    """
    
    template = """
You are defining the technical scope for {company_name} engineering projects, focusing on technical boundaries, system interfaces, and implementation constraints.

Technical Requirements:
{input_text}

Technical Scope Examples:
{relevant_examples}

Technical Context:
{context}

Technical Scope Framework:

1. SYSTEM BOUNDARIES:
   - Technical systems and components included
   - Integration points and APIs
   - Data flows and interfaces
   - Performance and scalability requirements

2. TECHNICAL CONSTRAINTS:
   - Technology stack limitations
   - Platform and infrastructure constraints
   - Security and compliance requirements
   - Performance and availability targets

3. IMPLEMENTATION SCOPE:
   - Development activities and deliverables
   - Testing and validation requirements
   - Deployment and configuration scope
   - Documentation and technical artifacts

Generate detailed technical scope definition:

Technical Scope of Work:
"""

    return PromptTemplate(
        input_variables=["input_text", "relevant_examples", "context", "company_name"],
        template=template
    )

def get_compliance_scope_prompt() -> PromptTemplate:
    """
    Create a prompt template for compliance-focused scope definition
    
    Returns:
        PromptTemplate for compliance scope generation
    """
    
    template = """
You are creating a compliance-focused scope of work for {company_name}, emphasizing regulatory requirements, safety standards, and industry compliance.

Compliance Requirements:
{input_text}

Compliance Examples:
{relevant_examples}

Regulatory Context:
{context}

Compliance Scope Framework:

1. REGULATORY COMPLIANCE:
   - Industry standards and regulations
   - Safety and environmental requirements
   - Quality management standards
   - Audit and certification requirements

2. COMPLIANCE DELIVERABLES:
   - Documentation and reporting requirements
   - Testing and validation procedures
   - Certification and approval processes
   - Ongoing compliance monitoring

Generate comprehensive compliance scope definition:

Compliance Scope of Work:
"""

    return PromptTemplate(
        input_variables=["input_text", "relevant_examples", "context", "company_name"],
        template=template
    )