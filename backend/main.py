from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Dict, Any, List, Optional
import uvicorn
import os
from datetime import datetime

from vector_store import VectorStore
from dummy_loader import load_dummy_proposals
from chains.description_chain import DescriptionChain
from chains.deliverables_chain import DeliverablesChain
from chains.timeline_chain import TimelineChain
from chains.cost_chain import CostChain
from chains.scope_chain import ScopeChain

app = FastAPI(title="Tata Motors Business Proposal Generator", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Initialize vector store and chains
vector_store = VectorStore()
description_chain = DescriptionChain(vector_store)
deliverables_chain = DeliverablesChain(vector_store)
timeline_chain = TimelineChain(vector_store)
cost_chain = CostChain(vector_store)
scope_chain = ScopeChain(vector_store)

# Pydantic models for request/response
class SectionRequest(BaseModel):
    input_text: str
    context: Dict[str, Any] = {}

class SectionResponse(BaseModel):
    section_name: str
    content: str
    timestamp: str
    retrieval_context: list = []

class FullProposalRequest(BaseModel):
    description: Optional[str] = ""
    deliverables: Optional[str] = ""
    timeline: Optional[str] = ""
    cost_breakdown: Optional[str] = ""
    scope_of_work: Optional[str] = ""
    selected_sections: List[str] = []  # New field to specify which sections to include

class FullProposalResponse(BaseModel):
    description: Optional[str] = ""
    deliverables: Optional[str] = ""
    timeline: Optional[str] = ""
    cost_breakdown: Optional[str] = ""
    scope_of_work: Optional[str] = ""
    selected_sections: List[str] = []
    timestamp: str
    proposal_title: str = "Tata Motors Business Proposal"

@app.on_event("startup")
async def startup_event():
    """Initialize the application with dummy proposals"""
    print("🚀 Starting Tata Motors Proposal Generator...")
    print("📚 Loading dummy proposals into vector store...")
    load_dummy_proposals(vector_store)
    print("✅ Application initialized successfully!")

@app.get("/")
async def root():
    return {"message": "Tata Motors Business Proposal Generator API", "status": "running"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

@app.post("/generate/description", response_model=SectionResponse)
async def generate_description(request: SectionRequest):
    """Generate business proposal description section"""
    try:
        result = description_chain.generate(request.input_text, request.context)
        
        # Store the generated content in vector store
        vector_store.add_document(
            f"Generated Description: {result['content'][:100]}...",
            {"section": "description", "timestamp": datetime.now().isoformat()}
        )
        
        return SectionResponse(
            section_name="description",
            content=result['content'],
            timestamp=datetime.now().isoformat(),
            retrieval_context=result.get('retrieval_context', [])
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating description: {str(e)}")

@app.post("/generate/deliverables", response_model=SectionResponse)
async def generate_deliverables(request: SectionRequest):
    """Generate business proposal deliverables section"""
    try:
        result = deliverables_chain.generate(request.input_text, request.context)
        
        # Store the generated content in vector store
        vector_store.add_document(
            f"Generated Deliverables: {result['content'][:100]}...",
            {"section": "deliverables", "timestamp": datetime.now().isoformat()}
        )
        
        return SectionResponse(
            section_name="deliverables",
            content=result['content'],
            timestamp=datetime.now().isoformat(),
            retrieval_context=result.get('retrieval_context', [])
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating deliverables: {str(e)}")

@app.post("/generate/timeline", response_model=SectionResponse)
async def generate_timeline(request: SectionRequest):
    """Generate business proposal timeline section"""
    try:
        result = timeline_chain.generate(request.input_text, request.context)
        
        # Store the generated content in vector store
        vector_store.add_document(
            f"Generated Timeline: {result['content'][:100]}...",
            {"section": "timeline", "timestamp": datetime.now().isoformat()}
        )
        
        return SectionResponse(
            section_name="timeline",
            content=result['content'],
            timestamp=datetime.now().isoformat(),
            retrieval_context=result.get('retrieval_context', [])
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating timeline: {str(e)}")

@app.post("/generate/cost", response_model=SectionResponse)
async def generate_cost(request: SectionRequest):
    """Generate business proposal cost breakdown section"""
    try:
        result = cost_chain.generate(request.input_text, request.context)
        
        # Store the generated content in vector store
        vector_store.add_document(
            f"Generated Cost Breakdown: {result['content'][:100]}...",
            {"section": "cost", "timestamp": datetime.now().isoformat()}
        )
        
        return SectionResponse(
            section_name="cost",
            content=result['content'],
            timestamp=datetime.now().isoformat(),
            retrieval_context=result.get('retrieval_context', [])
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating cost breakdown: {str(e)}")

@app.post("/generate/scope", response_model=SectionResponse)
async def generate_scope(request: SectionRequest):
    """Generate business proposal scope of work section"""
    try:
        result = scope_chain.generate(request.input_text, request.context)
        
        # Store the generated content in vector store
        vector_store.add_document(
            f"Generated Scope of Work: {result['content'][:100]}...",
            {"section": "scope", "timestamp": datetime.now().isoformat()}
        )
        
        return SectionResponse(
            section_name="scope",
            content=result['content'],
            timestamp=datetime.now().isoformat(),
            retrieval_context=result.get('retrieval_context', [])
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating scope: {str(e)}")

@app.post("/generate/full-proposal", response_model=FullProposalResponse)
async def generate_full_proposal(request: FullProposalRequest):
    """Generate complete business proposal using only selected sections"""
    try:
        # Validate that at least one section is selected
        if not request.selected_sections:
            raise HTTPException(
                status_code=400, 
                detail="At least one section must be selected for the full proposal"
            )
        
        # Prepare context from all available sections (for RAG enhancement)
        context = {
            "description": request.description,
            "deliverables": request.deliverables,
            "timeline": request.timeline,
            "cost_breakdown": request.cost_breakdown,
            "scope_of_work": request.scope_of_work
        }
        
        # Initialize response with empty values
        response_data = {
            "description": "",
            "deliverables": "",
            "timeline": "",
            "cost_breakdown": "",
            "scope_of_work": "",
            "selected_sections": request.selected_sections,
            "timestamp": datetime.now().isoformat(),
            "proposal_title": "Tata Motors Business Proposal"
        }
        
        # Generate only the selected sections
        sections_to_store = []
        
        if "description" in request.selected_sections and request.description:
            description_result = description_chain.generate(request.description, context)
            response_data["description"] = description_result['content']
            sections_to_store.append(f"Description: {description_result['content'][:200]}...")
        
        if "deliverables" in request.selected_sections and request.deliverables:
            deliverables_result = deliverables_chain.generate(request.deliverables, context)
            response_data["deliverables"] = deliverables_result['content']
            sections_to_store.append(f"Deliverables: {deliverables_result['content'][:200]}...")
        
        if "timeline" in request.selected_sections and request.timeline:
            timeline_result = timeline_chain.generate(request.timeline, context)
            response_data["timeline"] = timeline_result['content']
            sections_to_store.append(f"Timeline: {timeline_result['content'][:200]}...")
        
        if "cost" in request.selected_sections and request.cost_breakdown:
            cost_result = cost_chain.generate(request.cost_breakdown, context)
            response_data["cost_breakdown"] = cost_result['content']
            sections_to_store.append(f"Cost: {cost_result['content'][:200]}...")
        
        if "scope" in request.selected_sections and request.scope_of_work:
            scope_result = scope_chain.generate(request.scope_of_work, context)
            response_data["scope_of_work"] = scope_result['content']
            sections_to_store.append(f"Scope: {scope_result['content'][:200]}...")
        
        # Store the partial proposal in vector store
        if sections_to_store:
            partial_proposal = "\n".join(sections_to_store)
            vector_store.add_document(
                f"Partial Proposal ({len(request.selected_sections)} sections): {partial_proposal[:500]}...",
                {
                    "section": "partial_proposal", 
                    "timestamp": datetime.now().isoformat(),
                    "selected_sections": request.selected_sections
                }
            )
        
        return FullProposalResponse(**response_data)
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating full proposal: {str(e)}")

@app.get("/vector-store/stats")
async def get_vector_store_stats():
    """Get statistics about the vector store"""
    try:
        stats = vector_store.get_stats()
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting vector store stats: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)